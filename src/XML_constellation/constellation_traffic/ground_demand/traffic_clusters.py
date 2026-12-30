"""由预测 OD 构造链路级 ``load_prev`` 和互斥流量 cluster。

``load_prev`` 来自目标时刻基线拓扑上的 Unified 路由。每条预测 OD 都
沿最短路径累加到链路，而不是压缩成 sender/receiver 节点总量。cluster
只覆盖高负载卫星；每颗卫星最多属于一个 cluster，低流量区域保持
Global-LSL 基线连接。
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path

import numpy as np
from scipy.sparse import bmat, csr_matrix
from scipy.sparse.csgraph import dijkstra

try:
    from numba import njit
except ImportError:  # StarPerf 的最小安装仍可使用纯 Python 路径。
    njit = None

from src.XML_constellation.constellation_routing.routing_policy_plugin._routing_core import (
    DEFAULT_MIN_ELEVATION_DEG,
    UNIFIED_ASSIGNMENT_ROUNDS,
    unified_cost_values,
    unified_downlink_cost_values,
)

from .traffic_endpoints import (
    landing_satellites_by_ground_station,
    load_ground_stations,
    load_regions,
    nearest_ground_station_by_region,
    source_satellite_distribution_by_region,
)

from .pipeline_config import (
    CLUSTER_ROOT,
    LOAD_PREV_ROOT,
    MAX_ISL_DIST_KM,
    N_ORBITS,
    N_SATS,
    N_SATS_PER_ORBIT,
    SPEED_OF_LIGHT_KM_S,
    TOPOLOGY_VERSION,
    prediction_directory,
)


# 六个代表性时隙的消融结果表明，30% 在 Unified 综合目标上最优。
ACTIVE_SATELLITE_FRACTION = 0.30
MAX_CLUSTER_SATELLITES = 96
MIN_CLUSTER_SATELLITES = 4
# 正式实验按 500k×0.5 Mbps 设计；有效 downlink 容量与流量插件一致。
DESIGN_OFFERED_LOAD_MBPS = 250_000.0
DESIGN_DOWNLINK_CAPACITY_MBPS = 4_096.0 * 0.9


@dataclass(frozen=True)
class TrafficDesign:
    """单个目标时隙的预测流量设计输入；``grid_*`` 为兼容旧接口的基线字段。"""

    source: np.ndarray
    target_group: np.ndarray
    weight: np.ndarray
    landing_groups: tuple[tuple[int, ...], ...]
    grid_edges: np.ndarray
    grid_delay: np.ndarray
    link_load: np.ndarray
    node_load: np.ndarray
    downlink_load: np.ndarray
    delay_reference: float
    load_reference: float
    clusters: list[dict]

    @property
    def flows(self) -> "PredictedFlows":
        return PredictedFlows(
            self.source, self.target_group, self.weight, self.landing_groups
        )


@dataclass(frozen=True)
class PredictedFlows:
    """与真实注入一致的“源卫星→目标地面站服务集合”预测流。"""

    source: np.ndarray
    target_group: np.ndarray
    weight: np.ndarray
    landing_groups: tuple[tuple[int, ...], ...]


@dataclass(frozen=True)
class TrafficAssignment:
    """一次完整预测分配产生的 ISL、节点和 downlink 负载。"""

    edge_load: dict[tuple[int, int], float]
    node_load: np.ndarray
    downlink_load: np.ndarray


@dataclass(frozen=True)
class TopologyEvaluation:
    """供 batch exact gate 和实验共享的拓扑评估结果。"""

    score: float
    link_load: np.ndarray
    node_load: np.ndarray
    downlink_load: np.ndarray


def _accumulate_service_loads_numpy(
    next_hops: np.ndarray,
    orders: np.ndarray,
    initial_demands: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """沿最短路树传播流量；独立内核便于 Numba 加速。"""
    groups, satellites = next_hops.shape
    loads = np.zeros((satellites, satellites), dtype=np.float64)
    downlink = np.zeros(satellites, dtype=np.float64)
    for group in range(groups):
        demand = initial_demands[group].copy()
        for node in orders[group]:
            value = demand[node]
            following = next_hops[group, node]
            if value <= 0.0 or following < 0:
                continue
            if following == node:
                downlink[node] += value
                continue
            first = min(node, following)
            second = max(node, following)
            loads[first, second] += value
            demand[following] += value
    return loads, downlink


_accumulate_service_loads = (
    njit(cache=True)(_accumulate_service_loads_numpy)
    if njit is not None
    else _accumulate_service_loads_numpy
)


def _great_circle_distance_km(first: np.ndarray, second: np.ndarray) -> float:
    """H5 行格式为 ``[lon, lat, altitude_km]``。"""
    lon1, lat1, alt1 = map(float, first)
    lon2, lat2, alt2 = map(float, second)
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    value = (
        math.sin(dlat / 2.0) ** 2
        + math.cos(math.radians(lat1))
        * math.cos(math.radians(lat2))
        * math.sin(dlon / 2.0) ** 2
    )
    radius = 6_371.0 + (alt1 + alt2) / 2.0
    return 2.0 * radius * math.asin(min(1.0, math.sqrt(value)))


def satellite_distance_km(
    positions: np.ndarray, first: int, second: int
) -> float:
    return _great_circle_distance_km(
        positions[int(first) - 1], positions[int(second) - 1]
    )


def grid_edges(
    number_of_orbits: int = N_ORBITS,
    satellites_per_orbit: int = N_SATS_PER_ORBIT,
) -> np.ndarray:
    """返回无向 +Grid 边，卫星编号使用 1-based。"""
    edges = []
    for orbit in range(number_of_orbits):
        for phase in range(satellites_per_orbit):
            satellite = orbit * satellites_per_orbit + phase + 1
            edges.append(
                (
                    satellite,
                    orbit * satellites_per_orbit
                    + (phase + 1) % satellites_per_orbit
                    + 1,
                )
            )
            edges.append(
                (
                    satellite,
                    ((orbit + 1) % number_of_orbits)
                    * satellites_per_orbit
                    + phase
                    + 1,
                )
            )
    return np.asarray(edges, dtype=np.int16)


def grid_delay_values(positions: np.ndarray, edges: np.ndarray) -> np.ndarray:
    return np.asarray(
        [
            satellite_distance_km(positions, first, second)
            / SPEED_OF_LIGHT_KM_S
            for first, second in edges
        ],
        dtype=np.float64,
    )


def sparse_graph(
    edges: np.ndarray, values: np.ndarray, number_of_satellites: int = N_SATS
) -> csr_matrix:
    first = edges[:, 0].astype(int) - 1
    second = edges[:, 1].astype(int) - 1
    return csr_matrix(
        (
            np.concatenate((values, values)),
            (np.concatenate((first, second)), np.concatenate((second, first))),
        ),
        shape=(number_of_satellites, number_of_satellites),
    )


def load_predicted_flows(
    issued_at: int,
    target_timeslot: int,
    positions: np.ndarray,
    inclination: float = 53.0,
    minimum_elevation_deg: float = DEFAULT_MIN_ELEVATION_DEG,
) -> PredictedFlows:
    """按实际注入口径，把预测 OD 聚合为源卫星到目标地面站的服务流。"""
    directory = prediction_directory(issued_at, target_timeslot)
    path = directory / "pred_od.npz"
    if not path.exists():
        raise FileNotFoundError(f"缺少预测 OD：{path}")

    regions = load_regions()
    ground_stations = load_ground_stations()
    source_distribution = source_satellite_distribution_by_region(
        positions, regions, inclination, minimum_elevation_deg
    )
    region_ground_station = nearest_ground_station_by_region(regions, ground_stations)
    # 内部统一使用 1-based 卫星 ID，与 H5 delay 和拓扑边编号一致。
    landing_groups = tuple(
        tuple(satellite + 1 for satellite in group)
        for group in landing_satellites_by_ground_station(
            positions, ground_stations, minimum_elevation_deg
        )
    )
    with np.load(path) as data:
        region_source = data["i"].astype(int)
        region_target = data["j"].astype(int)
        od_weight = data["weights"].astype(float)

    aggregated: dict[tuple[int, int], float] = {}
    for source_region, target_region, value in zip(
        region_source, region_target, od_weight
    ):
        group = int(region_ground_station[int(target_region)])
        if value <= 0 or group < 0 or not landing_groups[group]:
            continue
        for satellite, probability in source_distribution[int(source_region)]:
            key = (int(satellite) + 1, group)
            aggregated[key] = aggregated.get(key, 0.0) + float(value) * probability

    keys = sorted(aggregated)
    return PredictedFlows(
        source=np.asarray([key[0] for key in keys], dtype=np.int16),
        target_group=np.asarray([key[1] for key in keys], dtype=np.int16),
        weight=np.asarray([aggregated[key] for key in keys], dtype=np.float64),
        landing_groups=landing_groups,
    )


def target_group_trees(
    graph: csr_matrix,
    target_group: np.ndarray,
    landing_groups: tuple[tuple[int, ...], ...],
    terminal_cost: np.ndarray | None = None,
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """只为当前流量实际使用的地面站构造多落地点最短路树。"""
    groups = [
        int(group)
        for group in np.unique(target_group)
        if 0 <= int(group) < len(landing_groups) and landing_groups[int(group)]
    ]
    terminal = (
        np.zeros(graph.shape[0] + 1, dtype=float)
        if terminal_cost is None
        else np.asarray(terminal_cost, dtype=float)
    )
    if terminal.shape != (graph.shape[0] + 1,):
        raise ValueError("terminal_cost 必须使用 1-based 卫星向量")

    # 每个目标组增加一个只出不进的虚拟源，它到组内落地卫星的边权就是
    # downlink terminal cost。这样一次只需计算“目标组数”棵最短路树，
    # 无需先为所有可落地卫星分别计算，再逐组取最小值。
    number_of_satellites = graph.shape[0]
    connector_rows = []
    connector_columns = []
    connector_values = []
    for row, group in enumerate(groups):
        for satellite in landing_groups[group]:
            connector_rows.append(row)
            connector_columns.append(int(satellite) - 1)
            connector_values.append(float(terminal[int(satellite)]))
    connector = csr_matrix(
        (connector_values, (connector_rows, connector_columns)),
        shape=(len(groups), number_of_satellites),
    )
    augmented = bmat(
        [
            [graph, csr_matrix((number_of_satellites, len(groups)))],
            [connector, csr_matrix((len(groups), len(groups)))],
        ],
        format="csr",
    )
    virtual_sources = number_of_satellites + np.arange(len(groups), dtype=int)
    distances, predecessors = dijkstra(
        augmented,
        directed=True,
        indices=virtual_sources,
        return_predecessors=True,
    )
    if distances.ndim == 1:
        distances = distances[None, :]
        predecessors = predecessors[None, :]

    trees: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    nodes = np.arange(number_of_satellites)
    for row, group in enumerate(groups):
        distance = distances[row, :number_of_satellites]
        next_hop = predecessors[row, :number_of_satellites].astype(np.int32)
        # 落地卫星的 predecessor 是虚拟源；服务路径应在该卫星结束。
        next_hop[next_hop >= number_of_satellites] = nodes[
            next_hop >= number_of_satellites
        ]
        trees[group] = distance, next_hop
    return trees


def _assign_service_loads(
    graph: csr_matrix,
    flows: PredictedFlows,
    terminal_cost: np.ndarray | None = None,
) -> tuple[dict[tuple[int, int], float], np.ndarray]:
    """分配服务流，同时累计 ISL 和最终落地卫星负载。"""
    trees = target_group_trees(
        graph, flows.target_group, flows.landing_groups, terminal_cost
    )
    groups = list(trees)
    distances = np.asarray([trees[group][0] for group in groups], dtype=np.float64)
    next_hops = np.asarray([trees[group][1] for group in groups], dtype=np.int32)
    demands = np.zeros((len(groups), graph.shape[0]), dtype=np.float64)
    group_row = {group: row for row, group in enumerate(groups)}
    rows = np.asarray([group_row[int(group)] for group in flows.target_group], dtype=int)
    np.add.at(
        demands,
        (rows, flows.source.astype(int) - 1),
        flows.weight,
    )
    orders = np.argsort(distances, axis=1)[:, ::-1].copy()
    load_matrix, landing_load = _accumulate_service_loads(
        next_hops, orders, demands
    )
    # 负载只可能出现在现有 ISL 上；扫描约 2E 个 CSR 项，而不是扫描
    # N×N 稠密矩阵，可显著降低数千次 exact 评估的固定开销。
    graph_rows = np.repeat(np.arange(graph.shape[0]), np.diff(graph.indptr))
    upper = graph_rows < graph.indices
    first = graph_rows[upper]
    second = graph.indices[upper]
    active = load_matrix[first, second] > 0.0
    first, second = first[active], second[active]
    loads = {
        (int(a) + 1, int(b) + 1): float(load_matrix[a, b])
        for a, b in zip(first, second)
    }
    downlink = np.zeros(graph.shape[0] + 1, dtype=float)
    downlink[1:] = landing_load
    return loads, downlink


def _assign_service_load(
    graph: csr_matrix, flows: PredictedFlows
) -> dict[tuple[int, int], float]:
    """兼容旧接口：只返回 ISL 链路负载。"""
    return _assign_service_loads(graph, flows)[0]


def service_weighted_shortest_cost(
    graph: csr_matrix,
    flows: PredictedFlows,
    terminal_cost: np.ndarray | None = None,
) -> float:
    """返回完整预测服务流的加权最短路平均代价。"""
    trees = target_group_trees(
        graph, flows.target_group, flows.landing_groups, terminal_cost
    )
    values = np.asarray(
        [
            trees[int(group)][0][int(source) - 1]
            if int(group) in trees
            else np.inf
            for source, group in zip(flows.source, flows.target_group)
        ],
        dtype=float,
    )
    if np.any(~np.isfinite(values) & (flows.weight > 0)):
        return float("inf")
    return float(
        np.dot(flows.weight, values) / max(float(flows.weight.sum()), 1e-15)
    )


def compute_traffic_load(
    graph: csr_matrix,
    flows: PredictedFlows,
    delay_reference: float,
    load_reference: float,
    rounds: int = UNIFIED_ASSIGNMENT_ROUNDS,
    offered_load_mbps: float = DESIGN_OFFERED_LOAD_MBPS,
    downlink_capacity_mbps: float = DESIGN_DOWNLINK_CAPACITY_MBPS,
) -> TrafficAssignment:
    """迭代生成 ISL 与 downlink 两类 ``load_prev``。

    第一次按 delay+hops 分配，后续使用相同路由的负载惩罚重新分配；MSA
    平滑避免流量在两条近似等价路径之间振荡。最终测试中的
    ``unified_routing`` 使用完全相同的单边代价。
    """
    state: dict[tuple[int, int], float] = {}
    downlink_state = np.zeros(graph.shape[0] + 1, dtype=float)
    reference = max(float(load_reference), 1e-15)
    for iteration in range(max(1, int(rounds))):
        # CSR 中每个 data 元素对应 indices 中同位置的列；逐行展开即可。
        rows = np.repeat(np.arange(graph.shape[0]), np.diff(graph.indptr))
        pressure = np.asarray(
            [
                state.get(tuple(sorted((int(row) + 1, int(column) + 1))), 0.0)
                / reference
                for row, column in zip(rows, graph.indices)
            ],
            dtype=float,
        )
        cost_graph = csr_matrix(
            (
                unified_cost_values(graph.data, pressure, delay_reference),
                graph.indices.copy(),
                graph.indptr.copy(),
            ),
            shape=graph.shape,
        )
        downlink_pressure = (
            downlink_state
            * float(offered_load_mbps)
            / max(float(downlink_capacity_mbps), 1e-15)
        )
        terminal_cost = np.zeros_like(downlink_pressure)
        terminal_cost[1:] = unified_downlink_cost_values(downlink_pressure[1:])
        assigned, assigned_downlink = _assign_service_loads(
            cost_graph, flows, terminal_cost
        )
        step = 1.0 / float(iteration + 1)
        state = {
            edge: (1.0 - step) * state.get(edge, 0.0)
            + step * assigned.get(edge, 0.0)
            for edge in state.keys() | assigned.keys()
        }
        downlink_state = (
            (1.0 - step) * downlink_state + step * assigned_downlink
        )

    node_load = np.zeros(graph.shape[0] + 1, dtype=float)
    for (first, second), value in state.items():
        node_load[first] += value
        node_load[second] += value
    return TrafficAssignment(state, node_load, downlink_state)


def compute_link_load(
    graph: csr_matrix,
    flows: PredictedFlows,
    delay_reference: float,
    load_reference: float,
    rounds: int = UNIFIED_ASSIGNMENT_ROUNDS,
) -> tuple[dict[tuple[int, int], float], np.ndarray]:
    """兼容旧调用；新代码应使用 ``compute_traffic_load``。"""
    result = compute_traffic_load(
        graph, flows, delay_reference, load_reference, rounds
    )
    return result.edge_load, result.node_load


def topology_references(
    edges: np.ndarray, delays: np.ndarray, flows: PredictedFlows
) -> tuple[float, float]:
    """从目标时隙 Global-LSL 基线得到所有候选拓扑共用的两个参考值。"""
    one_step = []
    for edge, delay in zip(edges, delays):
        orbit_a, phase_a = divmod(int(edge[0]) - 1, N_SATS_PER_ORBIT)
        orbit_b, phase_b = divmod(int(edge[1]) - 1, N_SATS_PER_ORBIT)
        orbit_delta = min(abs(orbit_a - orbit_b), N_ORBITS - abs(orbit_a - orbit_b))
        phase_delta = min(
            abs(phase_a - phase_b),
            N_SATS_PER_ORBIT - abs(phase_a - phase_b),
        )
        if orbit_delta + phase_delta == 1:
            one_step.append(float(delay))
    delay_reference = float(np.median(one_step or np.asarray(delays).tolist()))

    zero_pressure = np.zeros_like(delays, dtype=float)
    initial_cost = unified_cost_values(delays, zero_pressure, delay_reference)
    initial_load = _assign_service_load(sparse_graph(edges, initial_cost), flows)
    load_reference = max(max(initial_load.values(), default=0.0), 1e-15)
    return delay_reference, float(load_reference)


def evaluate_topology(
    edges: np.ndarray,
    delays: np.ndarray,
    flows: PredictedFlows,
    delay_reference: float,
    load_reference: float,
) -> tuple[float, np.ndarray, np.ndarray]:
    """兼容旧接口；完整结果由 ``evaluate_topology_full`` 返回。"""
    result = evaluate_topology_full(
        edges, delays, flows, delay_reference, load_reference
    )
    return result.score, result.link_load, result.node_load


def evaluate_topology_full(
    edges: np.ndarray,
    delays: np.ndarray,
    flows: PredictedFlows,
    delay_reference: float,
    load_reference: float,
) -> TopologyEvaluation:
    """重路由完整预测 OD，并在同一目标中计入 downlink pressure。"""
    graph = sparse_graph(edges, delays)
    assignment = compute_traffic_load(
        graph, flows, delay_reference, load_reference
    )
    loads = np.asarray(
        [
            assignment.edge_load.get(tuple(sorted(map(int, edge))), 0.0)
            for edge in edges
        ],
        dtype=float,
    )
    normalized = loads / max(float(load_reference), 1e-15)
    costs = unified_cost_values(delays, normalized, delay_reference)
    cost_graph = sparse_graph(edges, costs)
    downlink_pressure = (
        assignment.downlink_load
        * DESIGN_OFFERED_LOAD_MBPS
        / DESIGN_DOWNLINK_CAPACITY_MBPS
    )
    terminal_cost = np.zeros_like(downlink_pressure)
    terminal_cost[1:] = unified_downlink_cost_values(downlink_pressure[1:])
    score = service_weighted_shortest_cost(cost_graph, flows, terminal_cost)
    return TopologyEvaluation(
        score, loads, assignment.node_load, assignment.downlink_load
    )


def normalized_downlink_load(downlink_load: np.ndarray) -> np.ndarray:
    """把预测流量份额转换为与物理有效容量一致的 downlink pressure。"""
    values = np.asarray(downlink_load, dtype=float)
    if values.shape == (N_SATS + 1,):
        values = values[1:]
    if values.shape != (N_SATS,):
        raise ValueError("downlink_load 必须包含每颗卫星的负载")
    return (
        values * DESIGN_OFFERED_LOAD_MBPS / DESIGN_DOWNLINK_CAPACITY_MBPS
    ).astype(np.float32)


def normalized_load_matrix(
    edges: np.ndarray,
    loads: np.ndarray,
    load_reference: float,
    number_of_satellites: int = N_SATS,
) -> np.ndarray:
    """把与边数组对齐的负载转换为 Unified routing 使用的对称矩阵。"""
    matrix = np.zeros(
        (int(number_of_satellites) + 1, int(number_of_satellites) + 1),
        dtype=np.float32,
    )
    reference = max(float(load_reference), 1e-15)
    for (first, second), load in zip(edges, loads):
        value = float(load) / reference
        matrix[int(first), int(second)] = value
        matrix[int(second), int(first)] = value
    return matrix


def _connected_components(
    active: set[int], edge_load: dict[tuple[int, int], float]
) -> list[set[int]]:
    adjacency = {satellite: set() for satellite in active}
    for (first, second), value in edge_load.items():
        if value > 0 and first in active and second in active:
            adjacency[first].add(second)
            adjacency[second].add(first)
    components = []
    unseen = set(active)
    while unseen:
        seed = unseen.pop()
        component = {seed}
        stack = [seed]
        while stack:
            current = stack.pop()
            new_nodes = adjacency[current] & unseen
            unseen.difference_update(new_nodes)
            component.update(new_nodes)
            stack.extend(new_nodes)
        components.append(component)
    return components


def _split_component(
    component: set[int],
    edge_load: dict[tuple[int, int], float],
    node_load: np.ndarray,
    max_cluster_satellites: int = MAX_CLUSTER_SATELLITES,
) -> list[list[int]]:
    """按高负载邻接关系生长，成员在产生时就互斥。"""
    adjacency = {satellite: {} for satellite in component}
    for (first, second), value in edge_load.items():
        if first in component and second in component:
            adjacency[first][second] = value
            adjacency[second][first] = value

    result: list[list[int]] = []
    remaining = set(component)
    while remaining:
        seed = max(remaining, key=lambda satellite: node_load[satellite])
        group = [seed]
        remaining.remove(seed)
        while len(group) < max_cluster_satellites:
            candidates = {
                neighbor
                for member in group
                for neighbor in adjacency[member]
                if neighbor in remaining
            }
            if not candidates:
                break
            selected = max(
                candidates,
                key=lambda candidate: (
                    sum(adjacency[member].get(candidate, 0.0) for member in group),
                    node_load[candidate],
                ),
            )
            group.append(selected)
            remaining.remove(selected)
        if len(group) >= MIN_CLUSTER_SATELLITES:
            result.append(sorted(group))
    return result


def build_clusters(
    edge_load: dict[tuple[int, int], float],
    node_load: np.ndarray,
    active_fraction: float = ACTIVE_SATELLITE_FRACTION,
    max_cluster_satellites: int = MAX_CLUSTER_SATELLITES,
) -> list[dict]:
    """选择最高负载的卫星，并划分互不重叠的限规模 cluster。"""
    if not 0 < float(active_fraction) <= 1:
        raise ValueError("active_fraction 必须位于 (0, 1]")
    if int(max_cluster_satellites) < MIN_CLUSTER_SATELLITES:
        raise ValueError("max_cluster_satellites 不能小于最小 cluster 规模")
    positive = np.flatnonzero(node_load[1:] > 0) + 1
    if positive.size == 0:
        return []
    active_count = min(
        positive.size,
        max(MIN_CLUSTER_SATELLITES, math.ceil(N_SATS * float(active_fraction))),
    )
    order = positive[np.argsort(node_load[positive])[::-1]]
    active = set(map(int, order[:active_count]))

    groups = []
    for component in _connected_components(active, edge_load):
        groups.extend(
            _split_component(
                component,
                edge_load,
                node_load,
                int(max_cluster_satellites),
            )
        )

    peak = float(node_load.max()) or 1.0
    return [
        {
            "id": index,
            "satellites": group,
            "size": len(group),
            "node_load": [float(node_load[satellite]) for satellite in group],
            "normalized_load": [
                float(node_load[satellite] / peak) for satellite in group
            ],
        }
        for index, group in enumerate(groups)
    ]


def build_design(
    issued_at: int,
    target_timeslot: int,
    positions: np.ndarray,
    *,
    active_fraction: float = ACTIVE_SATELLITE_FRACTION,
    max_cluster_satellites: int = MAX_CLUSTER_SATELLITES,
    baseline_edges: np.ndarray | None = None,
    baseline_name: str = "grid",
    persist: bool = True,
) -> TrafficDesign:
    """构造并持久化一个目标时隙的预测负载与 cluster。"""
    flows = load_predicted_flows(issued_at, target_timeslot, positions)
    edges = (
        grid_edges()
        if baseline_edges is None
        else np.asarray(baseline_edges, dtype=np.int16)
    )
    delays = grid_delay_values(positions, edges)
    delay_reference, load_reference = topology_references(edges, delays, flows)
    graph = sparse_graph(edges, delays)
    assignment = compute_traffic_load(
        graph, flows, delay_reference, load_reference
    )
    edge_load_map = assignment.edge_load
    node_load = assignment.node_load
    downlink_load = assignment.downlink_load
    loads = np.asarray(
        [edge_load_map.get(tuple(sorted(map(int, edge))), 0.0) for edge in edges],
        dtype=float,
    )
    clusters = build_clusters(
        edge_load_map,
        node_load,
        active_fraction,
        max_cluster_satellites,
    )

    if persist:
        LOAD_PREV_ROOT.mkdir(parents=True, exist_ok=True)
        CLUSTER_ROOT.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            LOAD_PREV_ROOT / f"timeslot_{target_timeslot}.npz",
            edge_u=edges[:, 0],
            edge_v=edges[:, 1],
            load=loads.astype(np.float32),
            normalized_load=(loads / load_reference).astype(np.float32),
            node_load=node_load[1:].astype(np.float32),
            downlink_load=downlink_load[1:].astype(np.float32),
            normalized_downlink_load=normalized_downlink_load(downlink_load),
            delay_reference=np.float64(delay_reference),
            load_reference=np.float64(load_reference),
            issued_at=np.int16(issued_at),
            target_timeslot=np.int16(target_timeslot),
        )
        with (CLUSTER_ROOT / f"timeslot_{target_timeslot}.json").open(
            "w", encoding="utf8"
        ) as handle:
            json.dump(
                {
                    "topology_version": TOPOLOGY_VERSION,
                    "issued_at": issued_at,
                    "target_timeslot": target_timeslot,
                    "active_satellite_fraction_limit": float(active_fraction),
                    "active_satellites": sum(cluster["size"] for cluster in clusters),
                    "max_cluster_satellites": int(max_cluster_satellites),
                    "load_prev_topology": str(baseline_name),
                    "delay_reference": delay_reference,
                    "load_reference": load_reference,
                    "endpoint_mapping": "user_block_to_visible_satellite_and_ground_station",
                    "clusters": clusters,
                },
                handle,
                ensure_ascii=False,
                indent=2,
            )
    return TrafficDesign(
        source=flows.source,
        target_group=flows.target_group,
        weight=flows.weight,
        landing_groups=flows.landing_groups,
        grid_edges=edges,
        grid_delay=delays,
        link_load=loads,
        node_load=node_load,
        downlink_load=downlink_load,
        delay_reference=delay_reference,
        load_reference=load_reference,
        clusters=clusters,
    )
