"""从一次基线路由提取 Destination Potential 与流量加权 Remaining Hops。

路径上已经出现的 ``(卫星, 目标组)`` 使用实际微流路径统计；当前没有承载
该目标流量的潜在 shortcut 端点，才使用冻结目标树估计剩余 hop。
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from src.XML_constellation.constellation_traffic.ground_demand.pipeline_config import N_SATS
from src.XML_constellation.topology_pipeline.resilient.traffic_model import ResilientEvaluation


Edge = tuple[int, int]


@dataclass(frozen=True)
class HopPath:
    """一条基线微流的紧凑路径记录。"""

    source: int
    destination_group: int
    traffic_mbps: float
    nodes: tuple[int, ...]


@dataclass(frozen=True)
class HopState:
    """LHR 在线优化使用的只读基线路由摘要。"""

    destination_traffic: np.ndarray
    remaining_hops: np.ndarray
    tree_hops: np.ndarray
    hop_work: np.ndarray
    paths: tuple[HopPath, ...]
    directed_edge_traffic: dict[tuple[int, int, int], float]
    total_traffic_mbps: float

    def important_groups(self, satellite: int, top_k: int = 8) -> tuple[int, ...]:
        values = self.destination_traffic[int(satellite)]
        positive = np.flatnonzero(values > 0.0)
        if not positive.size:
            return ()
        ordered = positive[np.argsort(values[positive])[::-1]]
        return tuple(map(int, ordered[: max(1, int(top_k))]))

    @property
    def control_state_bytes(self) -> int:
        """返回主要数值状态的紧凑字节数，不计Python容器固定开销。"""
        arrays = (
            self.destination_traffic, self.remaining_hops,
            self.tree_hops, self.hop_work,
        )
        path_bytes = sum(16 + 2 * len(path.nodes) for path in self.paths)
        edge_bytes = 20 * len(self.directed_edge_traffic)
        return int(sum(value.nbytes for value in arrays) + path_bytes + edge_bytes)


def _path_nodes(source: int, path: tuple[Edge, ...]) -> tuple[int, ...]:
    nodes = [int(source)]
    for first, second in path:
        current = nodes[-1]
        if current == int(first):
            nodes.append(int(second))
        elif current == int(second):
            nodes.append(int(first))
        else:
            return ()
    return tuple(nodes)


def _hops_from_next_hop(next_hop: np.ndarray) -> np.ndarray:
    """从0-based next-hop树计算全部卫星到落地点的hop数。"""
    hops = np.full(N_SATS, np.inf, dtype=float)
    for start in range(N_SATS):
        if math.isfinite(float(hops[start])):
            continue
        chain: list[int] = []
        seen: set[int] = set()
        node = start
        base = None
        while 0 <= node < N_SATS and node not in seen:
            if math.isfinite(float(hops[node])):
                base = float(hops[node])
                break
            following = int(next_hop[node])
            if following < 0:
                break
            if following == node:
                hops[node] = 0.0
                base = 0.0
                break
            seen.add(node)
            chain.append(node)
            node = following
        if base is None:
            continue
        for current in reversed(chain):
            base += 1.0
            hops[current] = base
    return hops


def _average_tree_hops(
    evaluation: ResilientEvaluation,
    number_of_groups: int,
) -> np.ndarray:
    snapshot = evaluation.routing_snapshot
    if snapshot is None:
        raise ValueError("HopState需要capture_routing_state=True的基线路由")
    sums = np.zeros((N_SATS + 1, number_of_groups), dtype=float)
    counts = np.zeros_like(sums, dtype=np.int16)
    for class_trees in snapshot.class_trees:
        for group, (_distance, next_hop) in class_trees.items():
            group = int(group)
            if not 0 <= group < number_of_groups:
                continue
            values = _hops_from_next_hop(np.asarray(next_hop, dtype=np.int32))
            valid = np.isfinite(values)
            nodes = np.flatnonzero(valid) + 1
            sums[nodes, group] += values[valid]
            counts[nodes, group] += 1
    return np.divide(
        sums, counts,
        out=np.full_like(sums, np.inf),
        where=counts > 0,
    )


def extract_hop_state(evaluation: ResilientEvaluation) -> HopState:
    """只扫描一次基线微流，生成 LHR 所需的全部流量语义。"""
    trace = evaluation.trace
    groups = int(np.max(trace.target_group)) + 1 if trace.target_group.size else 1
    shape = (N_SATS + 1, groups)
    traffic = np.zeros(shape, dtype=float)
    weighted_hops = np.zeros(shape, dtype=float)
    directed: dict[tuple[int, int, int], float] = {}
    paths: list[HopPath] = []

    for index, raw_path in enumerate(trace.paths):
        source = int(trace.source[index])
        group = int(trace.target_group[index])
        amount = float(trace.offered_mbps[index])
        if amount <= 0.0 or not 0 <= group < groups:
            continue
        nodes = _path_nodes(source, raw_path)
        if not nodes or int(trace.landing[index]) <= 0:
            continue
        paths.append(HopPath(source, group, amount, nodes))
        last = len(nodes) - 1
        for position, node in enumerate(nodes):
            remaining = float(last - position)
            traffic[node, group] += amount
            weighted_hops[node, group] += amount * remaining
        for first, second in zip(nodes, nodes[1:]):
            key = int(first), int(second), group
            directed[key] = directed.get(key, 0.0) + amount

    tree_hops = _average_tree_hops(evaluation, groups)
    actual_hops = np.divide(
        weighted_hops, traffic,
        out=tree_hops.copy(),
        where=traffic > 0.0,
    )
    return HopState(
        destination_traffic=traffic,
        remaining_hops=actual_hops,
        tree_hops=tree_hops,
        hop_work=weighted_hops.sum(axis=1),
        paths=tuple(paths),
        directed_edge_traffic=directed,
        total_traffic_mbps=max(float(sum(path.traffic_mbps for path in paths)), 1e-12),
    )
