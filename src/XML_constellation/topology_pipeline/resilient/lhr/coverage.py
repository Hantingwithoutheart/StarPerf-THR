"""LHR 的流量语义覆盖表示。

一个 coverage atom 是 ``(有向边, 目的组)`` 上的基线流量。每个 atom 的权重
等于经过该跳的 Mbps，因此所有 atom 权重之和就是 traffic-weighted hop-work。
这种表示允许 Context 重叠，同时识别多个 Cluster 是否在重复优化同一段流量路径。
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable

from src.XML_constellation.topology_pipeline.resilient.lhr.state import HopState


CoverageKey = tuple[int, int, int]


@dataclass(frozen=True)
class HopWorkCoverage:
    """按键排序的稀疏 HopWork 覆盖向量。"""

    atoms: tuple[tuple[int, int, int, float], ...] = ()

    @property
    def total(self) -> float:
        return float(sum(row[3] for row in self.atoms))

    def weights(self) -> dict[CoverageKey, float]:
        return {
            (int(first), int(second), int(group)): float(weight)
            for first, second, group, weight in self.atoms
        }

    def destination_profile(self) -> dict[int, float]:
        result: dict[int, float] = {}
        for _first, _second, group, weight in self.atoms:
            result[int(group)] = result.get(int(group), 0.0) + float(weight)
        return result


def build_hopwork_coverage(
    state: HopState,
    entry_nodes: Iterable[int],
    destination_groups: Iterable[int],
) -> HopWorkCoverage:
    """收集从 Cluster 首次进入点开始的下游路径跳。

    同一条微流只从最早进入 Cluster 的节点开始计数，避免 Cluster 内多个路径节点
    对同一段流量重复累计。
    """
    entries = set(map(int, entry_nodes))
    groups = set(map(int, destination_groups))
    weights: dict[CoverageKey, float] = {}
    if not entries or not groups:
        return HopWorkCoverage()
    for path in state.paths:
        if path.destination_group not in groups:
            continue
        start = next(
            (index for index, node in enumerate(path.nodes[:-1]) if node in entries),
            None,
        )
        if start is None:
            continue
        for first, second in zip(path.nodes[start:-1], path.nodes[start + 1 :]):
            key = int(first), int(second), int(path.destination_group)
            weights[key] = weights.get(key, 0.0) + float(path.traffic_mbps)
    return HopWorkCoverage(tuple(
        (first, second, group, weight)
        for (first, second, group), weight in sorted(weights.items())
    ))


def marginal_coverage_gain(
    coverage: HopWorkCoverage,
    already_covered: dict[CoverageKey, float],
) -> float:
    """返回相对已选 Cluster 新增的 HopWork 覆盖量。"""
    return float(sum(
        max(float(weight) - already_covered.get((first, second, group), 0.0), 0.0)
        for first, second, group, weight in coverage.atoms
    ))


def update_covered(
    already_covered: dict[CoverageKey, float],
    coverage: HopWorkCoverage,
) -> None:
    """以逐 atom 最大值更新覆盖，避免重复 Cluster 重复累计收益。"""
    for first, second, group, weight in coverage.atoms:
        key = int(first), int(second), int(group)
        already_covered[key] = max(already_covered.get(key, 0.0), float(weight))


def weighted_overlap(first: HopWorkCoverage, second: HopWorkCoverage) -> float:
    """相对较小 Coverage 的加权包含度，范围为 0～1。"""
    a, b = first.weights(), second.weights()
    denominator = min(sum(a.values()), sum(b.values()))
    if denominator <= 0.0:
        return 0.0
    overlap = sum(min(weight, b.get(key, 0.0)) for key, weight in a.items())
    return float(overlap / denominator)


def profile_cosine(first: dict[int, float], second: dict[int, float]) -> float:
    """目的组 HopWork 分布的余弦相似度。"""
    common = set(first) & set(second)
    dot = sum(first[key] * second[key] for key in common)
    norm_a = math.sqrt(sum(value * value for value in first.values()))
    norm_b = math.sqrt(sum(value * value for value in second.values()))
    return float(dot / (norm_a * norm_b)) if norm_a > 0.0 and norm_b > 0.0 else 0.0


def total_network_hopwork(state: HopState) -> float:
    """返回基线路由全部已落地微流的 traffic-weighted hop-work。"""
    return float(sum(
        path.traffic_mbps * max(len(path.nodes) - 1, 0)
        for path in state.paths
    ))
