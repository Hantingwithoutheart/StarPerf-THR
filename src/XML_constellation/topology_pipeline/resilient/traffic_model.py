"""故障与高负载实验共用的物理拥塞模型。

本模块不读取或写入 H5。负载统一使用 Mbps，ISL/downlink 压力均按物理
容量归一化；拓扑设计和最终 OD 评估共用同一套迭代路由与 System QoE。
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix

from src.XML_constellation.constellation_routing.routing_policy_plugin._routing_core import (
    DEFAULT_MIN_ELEVATION_DEG,
)
from src.XML_constellation.constellation_traffic.ground_demand.pipeline_config import (
    N_SATS,
    prediction_directory,
)
from src.XML_constellation.constellation_traffic.ground_demand.traffic_clusters import (
    PredictedFlows,
    _assign_service_loads,
    sparse_graph,
    target_group_trees,
)
from src.XML_constellation.constellation_traffic.ground_demand.traffic_endpoints import (
    landing_satellites_by_ground_station,
    load_ground_stations,
    load_regions,
    nearest_ground_station_by_region,
    source_satellite_distribution_by_region,
)
from src.XML_constellation.topology_pipeline.resilient.routing_profiles import (
    routing_profile,
)


@dataclass(frozen=True)
class CongestionConfig:
    """物理容量和路由代价参数。"""

    offered_load_mbps: float = 250_000.0
    isl_capacity_mbps: float = 20_480.0 * 0.9
    downlink_capacity_mbps: float = 4_096.0 * 0.9
    beta_delay: float = 1.0
    beta_hops: float = 0.5
    beta_queue: float = 0.15
    safe_utilization: float = 0.85
    assignment_rounds: int = 8
    routing_classes: int = 4
    route_jitter: float = 0.05
    # routing_mode=single_path_ecmp 时，每个微流仍只选择一条路径；
    # route_jitter 只是确定性哈希打散近似等价路径，不会尝试备用路径。
    routing_mode: str = "single_path_ecmp"
    routing_profile: str = "balanced"
    ecmp_tolerance: float = 0.01
    # 必须高于正常可达路径代价，避免优化器通过主动丢流降低总成本。
    loss_penalty: float = 100.0
    # 路径项采用固定有界尺度；它必须小于未服务惩罚。
    qoe_path_cost_cap: float = 10.0
    risk_weight: float = 0.2
    # 目标 profile。qoe 保持历史 System QoE；其余 profile 只改变拓扑
    # 搜索的标量目标，原始 QoE 和四项分指标仍全部保留在报告中。
    objective_profile: str = "qoe"
    objective_hops_weight: float = 1.0
    objective_delay_weight: float = 1.0
    objective_risk_weight: float = 1.0
    objective_hops_reference: float = 5.0
    objective_delay_reference_ms: float = 30.0


@dataclass(frozen=True)
class CapacityProfile:
    """一组可复现实验容量；标称容量在生成配置时统一保留10%余量。"""

    name: str
    nominal_isl_mbps: float
    nominal_downlink_mbps: float
    description: str
    utilization_ratio: float = 0.9

    def congestion_config(
        self, offered_load_mbps: float, **overrides
    ) -> CongestionConfig:
        """生成路由配置，避免各实验重复处理容量安全系数。"""
        return CongestionConfig(
            offered_load_mbps=float(offered_load_mbps),
            isl_capacity_mbps=self.nominal_isl_mbps * self.utilization_ratio,
            downlink_capacity_mbps=(
                self.nominal_downlink_mbps * self.utilization_ratio
            ),
            **overrides,
        )


# Legacy 用于复现 StarPerf/ICARUS；Balanced 是让两类链路都有机会成为
# 瓶颈的实验校准档；Modern 只验证高容量代际下的敏感性，不代表 72×22
# 星座已经采用 V3 硬件。
CAPACITY_PROFILES = {
    profile.name: profile
    for profile in (
        CapacityProfile(
            "legacy",
            20_480.0,
            4_096.0,
            "StarPerf/ICARUS 早期容量：单条 ISL 20.48 Gbps，单星 downlink 4.096 Gbps",
        ),
        CapacityProfile(
            "balanced",
            8_000.0,
            8_000.0,
            "实验校准容量：ISL 与 downlink 均为 8 Gbps",
        ),
        CapacityProfile(
            "isl_stress",
            4_000.0,
            8_000.0,
            "ISL压力 Profile：ISL 4 Gbps、downlink 8 Gbps，用于放大星间链路拥塞",
        ),
        CapacityProfile(
            "isl_heavy_stress",
            2_000.0,
            8_000.0,
            "重ISL压力 Profile：ISL 2 Gbps、downlink 8 Gbps，用于多热点拥塞实验",
        ),
        CapacityProfile(
            "extreme_heavy",
            800.0,
            6_000.0,
            "极重ISL压力：有效ISL 0.72 Gbps、downlink 5.4 Gbps，用于2%至3%拥塞覆盖实验",
        ),
        CapacityProfile(
            "modern",
            400_000.0,
            1_000_000.0,
            "现代高容量敏感性：单条 ISL 400 Gbps，单星 downlink 1 Tbps",
        ),
    )
}


@dataclass(frozen=True)
class FlowEvaluation:
    """与输入 OD 顺序对齐的逐流结果，供公平的 Common-flow 比较。"""

    offered_mbps: np.ndarray
    served_mbps: np.ndarray
    qos_cost: np.ndarray
    hops: np.ndarray
    propagation_delay_ms: np.ndarray
    failure_reason: np.ndarray


@dataclass(frozen=True)
class FlowTrace:
    """预测路由的微流级只读轨迹，供局部拓扑特征复用。"""

    flow_id: np.ndarray
    route_class: np.ndarray
    source: np.ndarray
    target_group: np.ndarray
    offered_mbps: np.ndarray
    served_mbps: np.ndarray
    failure_reason: np.ndarray
    paths: tuple[tuple[tuple[int, int], ...], ...]
    landing: np.ndarray
    qos_cost: np.ndarray
    hops: np.ndarray
    propagation_delay_ms: np.ndarray


@dataclass(frozen=True)
class FixedPathThroughput:
    """固定单路径上的顺序无关最大吞吐量。"""

    maximum_mbps: float
    allocation_mbps: np.ndarray


@dataclass(frozen=True)
class RoutingSnapshot:
    """最后一轮冻结边权及目的组最短路树；仅在局部反事实评估时保存。"""

    graph: csr_matrix
    terminal_cost: np.ndarray
    class_trees: tuple[dict[int, tuple[np.ndarray, np.ndarray]], ...]


@dataclass(frozen=True)
class ResilientEvaluation:
    """一次完整重路由产生的可解释原始指标。"""

    unserved_fraction: float
    realized_throughput_mbps: float
    fixed_path_max_throughput_mbps: float
    admission_efficiency: float
    congestion_risk: float
    isl_congestion_risk: float
    downlink_congestion_risk: float
    qos_cost: float
    edge_load_mbps: dict[tuple[int, int], float]
    node_load_mbps: np.ndarray
    downlink_load_mbps: np.ndarray
    max_link_utilization: float
    p95_link_utilization: float
    links_above_safe: int
    links_over_capacity: int
    max_downlink_utilization: float
    average_hops: float
    average_propagation_delay_ms: float
    access_unavailable_fraction: float
    landing_unavailable_fraction: float
    network_unreachable_fraction: float
    isl_capacity_rejected_fraction: float
    downlink_capacity_rejected_fraction: float
    admitted_edge_load_mbps: dict[tuple[int, int], float]
    admitted_downlink_load_mbps: np.ndarray
    flows: FlowEvaluation
    trace: FlowTrace
    routing_snapshot: RoutingSnapshot | None = None



@dataclass(frozen=True)
class SystemQoE:
    """统一系统代价；各项都按场景内固定参考量归一化，越小越好。"""

    total_cost: float
    unserved_cost: float
    served_path_cost: float
    risk_cost: float
    normalized_risk: float


def canonical_qoe_components(
    offered: np.ndarray,
    served: np.ndarray,
    raw_qos: np.ndarray,
    risk: float,
    risk_reference: float,
    config: CongestionConfig,
    *,
    total_offered: float | None = None,
) -> tuple[float, float, float]:
    """统一 QoE 的三项代价；反事实近似与完整评价共用同一计算口径。"""
    offered = np.maximum(np.asarray(offered, dtype=float), 0.0)
    served = np.clip(np.asarray(served, dtype=float), 0.0, offered)
    denominator = max(
        float(offered.sum()) if total_offered is None else float(total_offered),
        1e-15,
    )
    finite_qos = np.where(np.isfinite(raw_qos), np.maximum(raw_qos, 0.0), 0.0)
    cap = float(config.qoe_path_cost_cap)
    if not 0.0 < cap < float(config.loss_penalty):
        raise ValueError("qoe_path_cost_cap 必须大于0且小于 loss_penalty")
    return (
        float(config.loss_penalty) * max(0.0, denominator - float(served.sum())) / denominator,
        float(np.dot(served, cap * np.tanh(finite_qos / cap))) / denominator,
        float(config.risk_weight) * float(risk) / max(float(risk_reference), 1e-12),
    )


def system_qoe(
    evaluation: ResilientEvaluation,
    risk_reference: float,
    config: CongestionConfig,
) -> SystemQoE:
    """把服务率、已服务路径质量和容量风险统一为单一代价。

    未服务流不具有有限路径代价，因此单独施加 loss_penalty；路径项仅按实际
    承载量累计，但以总 offered load 归一化。Risk 始终使用该场景损坏后的
    Global-LSL 作为固定参考，保证所有候选拓扑可直接比较。
    """
    unserved_cost, served_path_cost, risk_cost = canonical_qoe_components(
        evaluation.flows.offered_mbps,
        evaluation.flows.served_mbps,
        evaluation.flows.qos_cost,
        evaluation.congestion_risk,
        risk_reference,
        config,
    )
    normalized_risk = float(evaluation.congestion_risk) / max(
        float(risk_reference), 1e-12
    )
    if config.objective_profile == "qoe":
        total_cost = unserved_cost + served_path_cost + risk_cost
    else:
        # 用基线固定尺度，避免候选拓扑用自身峰值归一化而失去可比性。
        # 所有 profile 都保留 100 倍未服务惩罚，防止“丢流换低跳数”。
        hop_cost = float(config.objective_hops_weight) * (
            float(evaluation.average_hops)
            / max(float(config.objective_hops_reference), 1e-12)
        )
        delay_cost = float(config.objective_delay_weight) * (
            float(evaluation.average_propagation_delay_ms)
            / max(float(config.objective_delay_reference_ms), 1e-12)
        )
        total_cost = (
            unserved_cost
            + hop_cost
            + delay_cost
            + float(config.objective_risk_weight) * normalized_risk
        )
    return SystemQoE(
        total_cost=total_cost,
        unserved_cost=unserved_cost,
        served_path_cost=served_path_cost,
        risk_cost=risk_cost,
        normalized_risk=normalized_risk,
    )


def congestion_penalty(utilization: np.ndarray | float) -> np.ndarray:
    """容量附近快速增长的无量纲拥塞近似。

    超过容量后继续返回有限大惩罚，便于迭代分配从过载路径迁移流量；
    真正的不可服务需求由最终容量审计单独计入第一优先级。
    """
    rho = np.maximum(np.asarray(utilization, dtype=float), 0.0)
    below = np.minimum(rho, 0.999)
    value = below * below / np.maximum(1.0 - below, 1e-3)
    return value + np.square(np.maximum(rho - 1.0, 0.0)) * 10_000.0


def queue_cost_values(
    delay_seconds: np.ndarray,
    utilization: np.ndarray | float,
    delay_reference_seconds: float,
    config: CongestionConfig,
) -> np.ndarray:
    """Unified routing 使用的传播、跳数与非线性拥塞代价。"""
    reference = max(float(delay_reference_seconds), 1e-15)
    return (
        float(config.beta_delay) * np.asarray(delay_seconds, dtype=float) / reference
        + float(config.beta_hops)
        + float(config.beta_queue) * congestion_penalty(utilization)
    )


def random_dead_satellites(fraction: float, seed: int) -> frozenset[int]:
    """从全星座无放回均匀抽取 1-based 失效卫星。"""
    if not 0.0 <= float(fraction) < 1.0:
        raise ValueError("failure fraction 必须位于 [0, 1)")
    count = int(round(N_SATS * float(fraction)))
    rng = np.random.default_rng(int(seed))
    return frozenset(map(int, rng.choice(np.arange(1, N_SATS + 1), count, replace=False)))


def remove_dead_edges(
    edges: np.ndarray, dead_satellites: frozenset[int]
) -> np.ndarray:
    """删除所有以失效卫星为端点的链路。"""
    array = np.asarray(edges, dtype=np.int16)
    if not dead_satellites:
        return array.copy()
    dead = np.fromiter(dead_satellites, dtype=np.int16)
    keep = ~np.isin(array[:, 0], dead) & ~np.isin(array[:, 1], dead)
    return array[keep]


def remove_dead_from_flows(
    flows: PredictedFlows, dead_satellites: frozenset[int]
) -> PredictedFlows:
    """保留原始需求权重，只从落地集合剔除失效节点。

    源卫星失效的流量仍保留，随后会被计入未服务需求，避免评价时把困难
    流量静默删除。
    """
    landing = tuple(
        tuple(value for value in group if value not in dead_satellites)
        for group in flows.landing_groups
    )
    return PredictedFlows(flows.source, flows.target_group, flows.weight, landing)


def _load_ground_od_flows(
    path: Path,
    positions: np.ndarray,
    dead_satellites: frozenset[int],
    inclination: float = 53.0,
    minimum_elevation_deg: float = DEFAULT_MIN_ELEVATION_DEG,
) -> PredictedFlows:
    """把地面 OD 映射到存活的接入和落地卫星。"""
    regions = load_regions()
    ground_stations = load_ground_stations()
    source_distribution = source_satellite_distribution_by_region(
        positions, regions, inclination, minimum_elevation_deg
    )
    region_ground_station = nearest_ground_station_by_region(regions, ground_stations)
    landing_groups = tuple(
        tuple(
            satellite + 1
            for satellite in group
            if satellite + 1 not in dead_satellites
        )
        for group in landing_satellites_by_ground_station(
            positions, ground_stations, minimum_elevation_deg
        )
    )
    with np.load(path) as data:
        source_region = data["i"].astype(int)
        target_region = data["j"].astype(int)
        weights = data["weights"].astype(float)
    aggregated: dict[tuple[int, int], float] = {}
    for source, target, weight in zip(source_region, target_region, weights):
        group = int(region_ground_station[int(target)])
        if weight <= 0 or group < 0:
            continue
        surviving = [
            (int(satellite), float(probability))
            for satellite, probability in source_distribution[int(source)]
            if int(satellite) + 1 not in dead_satellites
        ]
        probability_sum = sum(probability for _, probability in surviving)
        if probability_sum <= 0:
            # 保留无法接入的需求，使其进入第一优先级，而不是静默删除。
            if dead_satellites:
                key = min(dead_satellites), group
                aggregated[key] = aggregated.get(key, 0.0) + float(weight)
            continue
        for satellite, probability in surviving:
            key = int(satellite) + 1, group
            aggregated[key] = (
                aggregated.get(key, 0.0)
                + float(weight) * probability / probability_sum
            )
    keys = sorted(aggregated)
    return PredictedFlows(
        np.asarray([key[0] for key in keys], dtype=np.int16),
        np.asarray([key[1] for key in keys], dtype=np.int16),
        np.asarray([aggregated[key] for key in keys], dtype=float),
        landing_groups,
    )


def load_actual_flows(
    timeslot: int,
    positions: np.ndarray,
    dead_satellites: frozenset[int] = frozenset(),
    inclination: float = 53.0,
    minimum_elevation_deg: float = DEFAULT_MIN_ELEVATION_DEG,
) -> PredictedFlows:
    """把真实 OD 映射为存活卫星上的服务流。"""
    path = Path("data/ground_demand/od_timeslot") / f"timeslot_{int(timeslot)}.npz"
    return _load_ground_od_flows(
        path,
        positions,
        dead_satellites,
        inclination,
        minimum_elevation_deg,
    )


def load_resilient_predicted_flows(
    issued_at: int,
    target_timeslot: int,
    positions: np.ndarray,
    dead_satellites: frozenset[int] = frozenset(),
    inclination: float = 53.0,
    minimum_elevation_deg: float = DEFAULT_MIN_ELEVATION_DEG,
) -> PredictedFlows:
    """把目标时隙预测 OD 映射为存活卫星上的服务流。"""
    path = prediction_directory(issued_at, target_timeslot) / "pred_od.npz"
    if not path.exists():
        raise FileNotFoundError(f"缺少预测 OD：{path}")
    return _load_ground_od_flows(
        path,
        positions,
        dead_satellites,
        inclination,
        minimum_elevation_deg,
    )


def _eligible_flows(
    flows: PredictedFlows, dead_satellites: frozenset[int]
) -> tuple[PredictedFlows, float, float, np.ndarray]:
    total = max(float(np.sum(flows.weight)), 1e-15)
    valid_group = np.asarray(
        [
            0 <= int(group) < len(flows.landing_groups)
            and bool(flows.landing_groups[int(group)])
            for group in flows.target_group
        ],
        dtype=bool,
    )
    valid_source = ~np.isin(
        flows.source,
        np.fromiter(dead_satellites, dtype=np.int16) if dead_satellites else [],
    )
    valid = valid_group & valid_source & (flows.weight > 0)
    eligible_weight = float(np.sum(flows.weight[valid]))
    scaled = flows.weight[valid] / total
    return (
        PredictedFlows(
            flows.source[valid],
            flows.target_group[valid],
            scaled,
            flows.landing_groups,
        ),
        total,
        eligible_weight / total,
        np.flatnonzero(valid),
    )


def _edge_utilization(
    graph: csr_matrix,
    state: dict[tuple[int, int], float],
    capacity: float,
) -> np.ndarray:
    rows = np.repeat(np.arange(graph.shape[0]), np.diff(graph.indptr))
    return np.asarray(
        [
            state.get(tuple(sorted((int(row) + 1, int(column) + 1))), 0.0)
            / max(float(capacity), 1e-15)
            for row, column in zip(rows, graph.indices)
        ],
        dtype=float,
    )


def _split_microflows(flows: PredictedFlows, classes: int) -> PredictedFlows:
    """把聚合OD拆成等量微流；每条微流仍只选择并尝试一条路径。"""
    count = max(1, int(classes))
    if count == 1 or not len(flows.weight):
        return flows
    return PredictedFlows(
        source=np.repeat(flows.source, count),
        target_group=np.repeat(flows.target_group, count),
        weight=np.repeat(flows.weight / count, count),
        landing_groups=flows.landing_groups,
    )


def _class_graph(graph: csr_matrix, route_class: int, jitter: float) -> csr_matrix:
    """给近似等价路径施加可复现微扰，模拟现实中的逐流ECMP哈希。"""
    if route_class == 0 or jitter <= 0.0:
        return graph
    rows = np.repeat(np.arange(graph.shape[0]), np.diff(graph.indptr)).astype(np.uint64)
    columns = graph.indices.astype(np.uint64)
    first, second = np.minimum(rows, columns), np.maximum(rows, columns)
    # 无随机状态的整数哈希：同一场景、拓扑和微流始终选择相同路径。
    hashed = (
        first * np.uint64(1_103_515_245)
        + second * np.uint64(12_345)
        + np.uint64(route_class * 2_654_435_761)
    ) & np.uint64(0xFFFF)
    factor = 1.0 + float(jitter) * hashed.astype(float) / 65535.0
    return csr_matrix(
        (graph.data * factor, graph.indices.copy(), graph.indptr.copy()),
        shape=graph.shape,
    )


def _class_trees(
    graph: csr_matrix,
    flows: PredictedFlows,
    terminal_cost: np.ndarray,
    classes: int,
    jitter: float,
) -> list[dict[int, tuple[np.ndarray, np.ndarray]]]:
    return [
        target_group_trees(
            _class_graph(graph, route_class, jitter),
            flows.target_group[route_class::classes],
            flows.landing_groups,
            terminal_cost,
        )
        for route_class in range(classes)
    ]


def _assign_microflow_loads(
    graph: csr_matrix,
    flows: PredictedFlows,
    terminal_cost: np.ndarray,
    classes: int,
    jitter: float,
) -> tuple[dict[tuple[int, int], float], np.ndarray]:
    """按路由类分别求最短路再合并负载，避免大聚合流整块汇聚。"""
    total: dict[tuple[int, int], float] = {}
    downlink = np.zeros(graph.shape[0] + 1, dtype=float)
    for route_class in range(classes):
        selected = np.arange(route_class, len(flows.weight), classes)
        if not selected.size:
            continue
        part = PredictedFlows(
            flows.source[selected], flows.target_group[selected], flows.weight[selected],
            flows.landing_groups,
        )
        assigned, landed = _assign_service_loads(
            _class_graph(graph, route_class, jitter), part, terminal_cost
        )
        for edge, load in assigned.items():
            total[edge] = total.get(edge, 0.0) + load
        downlink += landed
    return total, downlink


def _flow_path_metrics(
    trees: dict[int, tuple[np.ndarray, np.ndarray]],
    flows: PredictedFlows,
    edge_delay: dict[tuple[int, int], float],
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    list[tuple[tuple[int, int], ...]],
    np.ndarray,
]:
    """返回唯一选定路径的指标、ISL 序列和落地卫星。"""
    count = len(flows.weight)
    qos = np.full(count, np.inf, dtype=float)
    hops = np.full(count, np.inf, dtype=float)
    propagation_ms = np.full(count, np.inf, dtype=float)
    paths: list[tuple[tuple[int, int], ...]] = [tuple() for _ in range(count)]
    landing = np.full(count, -1, dtype=np.int16)
    for index, (source, group) in enumerate(zip(flows.source, flows.target_group)):
        tree = trees.get(int(group))
        if tree is None or not math.isfinite(float(tree[0][int(source) - 1])):
            continue
        node = int(source) - 1
        path_hops = 0
        path_delay = 0.0
        path_edges: list[tuple[int, int]] = []
        for _ in range(N_SATS):
            following = int(tree[1][node])
            if following < 0:
                break
            if following == node:
                qos[index] = float(tree[0][int(source) - 1])
                hops[index] = float(path_hops)
                propagation_ms[index] = float(path_delay) * 1_000.0
                paths[index] = tuple(path_edges)
                landing[index] = node + 1
                break
            edge = tuple(sorted((node + 1, following + 1)))
            path_edges.append(edge)
            path_delay += edge_delay[edge]
            path_hops += 1
            node = following
    return qos, hops, propagation_ms, paths, landing


def _microflow_path_metrics(
    graph: csr_matrix,
    flows: PredictedFlows,
    terminal_cost: np.ndarray,
    edge_delay: dict[tuple[int, int], float],
    classes: int,
    jitter: float,
    capture_trees: bool = False,
):
    """恢复各路由类的单一路径，并保持结果与微流输入顺序一致。"""
    count = len(flows.weight)
    qos = np.full(count, np.inf)
    hops = np.full(count, np.inf)
    delay = np.full(count, np.inf)
    paths = [tuple() for _ in range(count)]
    landing = np.full(count, -1, dtype=np.int16)
    saved_trees = []
    for route_class in range(classes):
        selected = np.arange(route_class, count, classes)
        if not selected.size:
            if capture_trees:
                saved_trees.append({})
            continue
        part = PredictedFlows(
            flows.source[selected], flows.target_group[selected], flows.weight[selected],
            flows.landing_groups,
        )
        trees = target_group_trees(
            _class_graph(graph, route_class, jitter),
            part.target_group,
            part.landing_groups,
            terminal_cost,
        )
        if capture_trees:
            saved_trees.append(trees)
        values = _flow_path_metrics(trees, part, edge_delay)
        qos[selected], hops[selected], delay[selected] = values[:3]
        for destination, path in zip(selected, values[3]):
            paths[int(destination)] = path
        landing[selected] = values[4]
    return qos, hops, delay, paths, landing, tuple(saved_trees)


def _single_path_capacity_audit(
    offered_mbps: np.ndarray,
    eligible_indices: np.ndarray,
    finite: np.ndarray,
    paths: list[tuple[tuple[int, int], ...]],
    landing: np.ndarray,
    config: CongestionConfig,
) -> tuple[
    np.ndarray,
    dict[tuple[int, int], float],
    dict[tuple[int, int], float],
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """沿每条流唯一选定的路径注入一次，不重路由也不全局缩放。"""
    served = np.zeros_like(offered_mbps)
    reasons = np.full(offered_mbps.shape, "network_unreachable", dtype="U32")
    attempted_edges: dict[tuple[int, int], float] = {}
    admitted_edges: dict[tuple[int, int], float] = {}
    attempted_downlink = np.zeros(N_SATS + 1, dtype=float)
    admitted_downlink = np.zeros(N_SATS + 1, dtype=float)

    for local_index, original_index in enumerate(eligible_indices):
        if not finite[local_index]:
            continue
        demand = float(offered_mbps[original_index])
        path = paths[local_index]
        target = int(landing[local_index])
        edge_remaining = min(
            (
                float(config.isl_capacity_mbps) - admitted_edges.get(edge, 0.0)
                for edge in path
            ),
            default=math.inf,
        )
        downlink_remaining = (
            float(config.downlink_capacity_mbps) - admitted_downlink[target]
        )
        admitted = max(0.0, min(demand, edge_remaining, downlink_remaining))
        served[original_index] = admitted
        if admitted >= demand - 1e-12:
            reasons[original_index] = "served"
        elif downlink_remaining <= edge_remaining:
            reasons[original_index] = "downlink_capacity"
        else:
            reasons[original_index] = "isl_capacity"
        for edge in path:
            attempted_edges[edge] = attempted_edges.get(edge, 0.0) + demand
            admitted_edges[edge] = admitted_edges.get(edge, 0.0) + admitted
        attempted_downlink[target] += demand
        admitted_downlink[target] += admitted
    return (
        served,
        attempted_edges,
        admitted_edges,
        attempted_downlink,
        admitted_downlink,
        reasons,
    )


def fixed_path_max_throughput(
    offered_mbps: np.ndarray,
    eligible_indices: np.ndarray,
    finite: np.ndarray,
    paths: list[tuple[tuple[int, int], ...]],
    landing: np.ndarray,
    config: CongestionConfig,
) -> FixedPathThroughput:
    """在线性容量约束下求固定路径的最大总吞吐量。

    路径和落地卫星完全沿用 Unified Routing；优化变量只有每条微流的承载量，
    因而结果不依赖流量数组的先后顺序，也不会引入备用路径或多路径路由。
    """
    offered = np.maximum(np.asarray(offered_mbps, dtype=float), 0.0)
    eligible_indices = np.asarray(eligible_indices, dtype=int)
    finite = np.asarray(finite, dtype=bool)
    valid_local = np.flatnonzero(finite)
    allocation = np.zeros_like(offered)
    if not valid_local.size:
        return FixedPathThroughput(0.0, allocation)

    demands = offered[eligible_indices[valid_local]]
    resource_rows: dict[tuple[str, object], int] = {}
    capacities: list[float] = []
    rows: list[int] = []
    columns: list[int] = []

    def resource_row(key: tuple[str, object], capacity: float) -> int:
        row = resource_rows.get(key)
        if row is None:
            row = len(resource_rows)
            resource_rows[key] = row
            capacities.append(float(capacity))
        return row

    for column, local_index in enumerate(valid_local):
        # 无向ISL的两个方向共用当前实验定义中的一份容量。
        canonical_edges = {
            tuple(sorted(map(int, edge))) for edge in paths[int(local_index)]
        }
        for edge in canonical_edges:
            rows.append(resource_row(("isl", edge), config.isl_capacity_mbps))
            columns.append(column)
        target = int(landing[int(local_index)])
        if target > 0:
            rows.append(resource_row(("downlink", target), config.downlink_capacity_mbps))
            columns.append(column)

    matrix = csr_matrix(
        (np.ones(len(rows), dtype=float), (rows, columns)),
        shape=(len(resource_rows), len(valid_local)),
    )
    result = linprog(
        -np.ones(len(valid_local), dtype=float),
        A_ub=matrix,
        b_ub=np.asarray(capacities, dtype=float),
        bounds=np.column_stack((np.zeros(len(valid_local), dtype=float), demands)),
        method="highs",
    )
    if not result.success:
        raise RuntimeError(f"固定路径最大吞吐量求解失败：{result.message}")
    allocation[eligible_indices[valid_local]] = np.asarray(result.x, dtype=float)
    return FixedPathThroughput(float(allocation.sum()), allocation)


def common_flow_qos(
    reference: ResilientEvaluation,
    candidate: ResilientEvaluation,
) -> dict[str, float | None]:
    """在两种拓扑共同承载的同一部分流量上比较路径质量。

    每条流的共同流量取两边实际服务量的较小值。这样成功率更高的拓扑
    不会因为额外承载困难流而在 QoS 对比中受到不公平惩罚。
    """
    first = reference.flows
    second = candidate.flows
    if first.offered_mbps.shape != second.offered_mbps.shape or not np.allclose(
        first.offered_mbps, second.offered_mbps, rtol=1e-9, atol=1e-9
    ):
        raise ValueError("Common-flow QoS 只能比较同一组且顺序一致的 OD 流")

    shared = np.minimum(first.served_mbps, second.served_mbps)
    finite = (
        (shared > 0.0)
        & np.isfinite(first.qos_cost)
        & np.isfinite(second.qos_cost)
    )
    shared = np.where(finite, shared, 0.0)
    active = shared > 0.0
    total = float(shared.sum())
    offered = max(float(first.offered_mbps.sum()), 1e-15)

    def weighted(values: np.ndarray) -> float | None:
        return (
            float(np.dot(shared[active], values[active]) / total)
            if total > 0.0
            else None
        )

    reference_qos = weighted(first.qos_cost)
    candidate_qos = weighted(second.qos_cost)
    gain = (
        (reference_qos - candidate_qos) / reference_qos * 100.0
        if reference_qos not in (None, 0.0) and candidate_qos is not None
        else None
    )
    return {
        "common_served_mbps": total,
        "common_fraction_of_offered_load": total / offered,
        "reference_qos_cost": reference_qos,
        "candidate_qos_cost": candidate_qos,
        "qos_improvement_percent": gain,
        "reference_average_hops": weighted(first.hops),
        "candidate_average_hops": weighted(second.hops),
        "reference_propagation_delay_ms": weighted(first.propagation_delay_ms),
        "candidate_propagation_delay_ms": weighted(second.propagation_delay_ms),
    }


def peak_capacity_utilization(evaluation: ResilientEvaluation) -> float:
    """返回 ISL 与 downlink 中较高的峰值利用率。"""
    return max(
        float(evaluation.max_link_utilization),
        float(evaluation.max_downlink_utilization),
    )


def calibrate_profile_load(
    edges: np.ndarray,
    delays: np.ndarray,
    flows: PredictedFlows,
    dead_satellites: frozenset[int],
    delay_reference: float,
    profile: CapacityProfile,
    target_utilization: float,
    initial_load_mbps: float = 40_000.0,
    iterations: int = 10,
    mode: str = "peak",
    overload_target: float = 0.025,
    peak_min: float = 1.20,
    peak_max: float = 2.00,
    routing_classes: int = 4,
    assignment_rounds: int = 8,
    route_jitter: float = 0.05,
    routing_mode: str = "single_path_ecmp",
    routing_profile_name: str = "balanced",
    ecmp_tolerance: float = 0.01,
) -> tuple[CongestionConfig, ResilientEvaluation, dict[str, float | int]]:
    """用损坏后静态基线校准给定 Profile 的等压力业务量。

    路由会随负载变化，因此保留全部试探中最接近目标的一次，而不是假设
    峰值利用率绝对单调。校准只应使用预测流量，避免向拓扑设计泄露真实 OD。
    """
    target = float(target_utilization)
    preference = routing_profile(routing_profile_name)
    if target <= 0.0 or mode not in {"peak", "isl_overload_fraction"}:
        raise ValueError("目标利用率必须为正数")

    def measured(value: ResilientEvaluation) -> float:
        if mode == "peak":
            return peak_capacity_utilization(value)
        edge_count = max(len(edges), 1)
        return float(value.links_over_capacity) / edge_count

    target_metric = target if mode == "peak" else float(overload_target)

    def distance(value: ResilientEvaluation) -> float:
        # 覆盖率是主校准目标；峰值范围只做诊断，避免它反过来把覆盖率
        # 从2.5%压回不足1%。若两者不可兼得，报告会明确标出告警。
        return abs(measured(value) - target_metric)

    evaluations: list[tuple[float, ResilientEvaluation]] = []

    def evaluate(offered_load: float) -> ResilientEvaluation:
        config = profile.congestion_config(
            max(float(offered_load), 1e-6),
            routing_classes=max(1, int(routing_classes)),
            assignment_rounds=max(1, int(assignment_rounds)),
            route_jitter=float(route_jitter),
            routing_mode=str(routing_mode),
            routing_profile=preference.name,
            beta_delay=preference.delay_weight,
            beta_hops=preference.hop_weight,
            beta_queue=preference.congestion_weight,
            ecmp_tolerance=float(ecmp_tolerance),
        )
        result = evaluate_resilient_topology(
            edges,
            delays,
            flows,
            dead_satellites,
            delay_reference,
            config,
        )
        evaluations.append((config.offered_load_mbps, result))
        return result

    lower = 0.0
    upper = max(float(initial_load_mbps), 1.0)
    upper_result = evaluate(upper)
    if mode == "isl_overload_fraction":
        # 极低容量Profile在默认40 Gbps起点就可能远超峰值保护；补充向下
        # 探测点，确保“目标覆盖率不可达”时仍能返回物理合理的最大压力点。
        for exponent in range(1, 7):
            evaluate(upper / (2**exponent))
    expansions = 0
    while measured(upper_result) < target_metric and expansions < 20:
        lower = upper
        upper *= 2.0
        upper_result = evaluate(upper)
        expansions += 1

    for _ in range(max(1, int(iterations))):
        middle = (lower + upper) / 2.0
        result = evaluate(middle)
        if measured(result) < target_metric:
            lower = middle
        else:
            upper = middle

    selectable = evaluations
    if mode == "isl_overload_fraction":
        guarded = [
            item for item in evaluations
            if item[1].max_link_utilization <= peak_max
        ]
        # 峰值保护是物理合理性的硬约束；不可同时达到覆盖率时宁可报告
        # “目标不可达”，也不制造利用率达到数倍容量的超级瓶颈。
        selectable = guarded or evaluations
    offered_load, best = min(selectable, key=lambda item: distance(item[1]))
    config = profile.congestion_config(
        offered_load,
        routing_classes=max(1, int(routing_classes)),
        assignment_rounds=max(1, int(assignment_rounds)),
        route_jitter=float(route_jitter),
        routing_mode=str(routing_mode),
        routing_profile=preference.name,
        beta_delay=preference.delay_weight,
        beta_hops=preference.hop_weight,
        beta_queue=preference.congestion_weight,
        ecmp_tolerance=float(ecmp_tolerance),
    )
    return config, best, {
        "calibration_mode": mode,
        "target_peak_utilization": target if mode == "peak" else None,
        "target_isl_overload_fraction": (
            float(overload_target) if mode == "isl_overload_fraction" else None
        ),
        "achieved_isl_overload_fraction": (
            float(best.links_over_capacity) / max(len(edges), 1)
        ),
        "achieved_peak_utilization": peak_capacity_utilization(best),
        "achieved_isl_utilization": float(best.max_link_utilization),
        "achieved_downlink_utilization": float(best.max_downlink_utilization),
        "peak_guard_min": float(peak_min) if mode == "isl_overload_fraction" else None,
        "peak_guard_max": float(peak_max) if mode == "isl_overload_fraction" else None,
        "peak_guard_satisfied": (
            bool(peak_min <= best.max_link_utilization <= peak_max)
            if mode == "isl_overload_fraction" else None
        ),
        "overload_target_satisfied": (
            bool(abs(measured(best) - target_metric) <= 0.005)
            if mode == "isl_overload_fraction" else None
        ),
        "calibrated_offered_load_mbps": float(offered_load),
        "evaluations": len(evaluations),
        "routing_classes": int(routing_classes),
        "assignment_rounds": int(assignment_rounds),
        "route_jitter": float(route_jitter),
        "routing_mode": str(routing_mode),
        "routing_profile": preference.name,
        "routing_weights": {
            "delay": preference.delay_weight,
            "hop": preference.hop_weight,
            "congestion": preference.congestion_weight,
        },
        "ecmp_tolerance": float(ecmp_tolerance),
    }


def evaluate_resilient_topology(
    edges: np.ndarray,
    delays: np.ndarray,
    flows: PredictedFlows,
    dead_satellites: frozenset[int],
    delay_reference: float,
    config: CongestionConfig,
    *,
    capture_routing_state: bool = False,
    compute_fixed_path_max: bool = False,
) -> ResilientEvaluation:
    """迭代分配完整 OD，返回字典序目标和原始物理指标。"""
    edges = np.asarray(edges, dtype=np.int16)
    delays = np.asarray(delays, dtype=float)
    original_flows = remove_dead_from_flows(flows, dead_satellites)
    flows = _split_microflows(original_flows, config.routing_classes)
    eligible, total_weight, _, eligible_indices = _eligible_flows(
        flows, dead_satellites
    )
    base_graph = sparse_graph(edges, delays)
    state: dict[tuple[int, int], float] = {}
    downlink_state = np.zeros(N_SATS + 1, dtype=float)
    final_graph = base_graph
    final_terminal = np.zeros(N_SATS + 1, dtype=float)

    if eligible.weight.size:
        scaled = PredictedFlows(
            eligible.source,
            eligible.target_group,
            eligible.weight * float(config.offered_load_mbps),
            eligible.landing_groups,
        )
        for iteration in range(max(1, int(config.assignment_rounds))):
            utilization = _edge_utilization(
                base_graph, state, config.isl_capacity_mbps
            )
            final_graph = csr_matrix(
                (
                    queue_cost_values(
                        base_graph.data, utilization, delay_reference, config
                    ),
                    base_graph.indices.copy(),
                    base_graph.indptr.copy(),
                ),
                shape=base_graph.shape,
            )
            downlink_utilization = downlink_state / max(
                float(config.downlink_capacity_mbps), 1e-15
            )
            final_terminal = np.zeros(N_SATS + 1, dtype=float)
            final_terminal[1:] = (
                float(config.beta_queue)
                * congestion_penalty(downlink_utilization[1:])
            )
            assigned, assigned_downlink = _assign_microflow_loads(
                final_graph,
                scaled,
                final_terminal,
                max(1, int(config.routing_classes)),
                float(config.route_jitter),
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

        # 用最终 MSA 状态重建一次路由代价，避免指标仍引用上一轮压力。
        utilization = _edge_utilization(
            base_graph, state, config.isl_capacity_mbps
        )
        final_graph = csr_matrix(
            (
                queue_cost_values(
                    base_graph.data, utilization, delay_reference, config
                ),
                base_graph.indices.copy(),
                base_graph.indptr.copy(),
            ),
            shape=base_graph.shape,
        )
        downlink_utilization = downlink_state / max(
            float(config.downlink_capacity_mbps), 1e-15
        )
        final_terminal = np.zeros(N_SATS + 1, dtype=float)
        final_terminal[1:] = (
            float(config.beta_queue)
            * congestion_penalty(downlink_utilization[1:])
        )

    delay_by_edge = {
        tuple(sorted(map(int, edge))): float(delay)
        for edge, delay in zip(edges, delays)
    }
    flow_qos, flow_hops, flow_delay_ms, flow_paths, flow_landing, saved_trees = (
        _microflow_path_metrics(
            final_graph,
            eligible,
            final_terminal,
            delay_by_edge,
            max(1, int(config.routing_classes)),
            float(config.route_jitter),
            capture_trees=capture_routing_state,
        )
        if eligible.weight.size
        else (
            np.asarray([], dtype=float), np.asarray([], dtype=float),
            np.asarray([], dtype=float), [], np.asarray([], dtype=np.int16), ()
        )
    )
    finite = np.isfinite(flow_qos)
    # 保存与原始输入顺序一致的逐流结果；每条流只选一条路径并注入一次。
    offered_mbps = (
        np.maximum(np.asarray(flows.weight, dtype=float), 0.0)
        / max(float(total_weight), 1e-15)
        * float(config.offered_load_mbps)
    )
    original_finite = eligible_indices[finite]
    (
        served_mbps,
        attempted_edges,
        admitted_edges,
        attempted_downlink,
        admitted_downlink,
        failure_reason,
    ) = (
        _single_path_capacity_audit(
            offered_mbps,
            eligible_indices,
            finite,
            flow_paths,
            flow_landing,
            config,
        )
    )
    # Risk、stress 和 cluster 热点都必须与最终唯一选定路径一致，MSA 状态
    # 只用于求路，不作为最终尝试负载。
    state = attempted_edges
    edge_load = np.asarray(
        [state.get(tuple(sorted(map(int, edge))), 0.0) for edge in edges],
        dtype=float,
    )
    downlink_state = attempted_downlink
    link_utilization = edge_load / max(float(config.isl_capacity_mbps), 1e-15)
    downlink_utilization = downlink_state[1:] / max(
        float(config.downlink_capacity_mbps), 1e-15
    )
    link_risk = np.square(
        np.maximum(link_utilization - float(config.safe_utilization), 0.0)
    ).sum()
    downlink_risk = np.square(
        np.maximum(downlink_utilization - float(config.safe_utilization), 0.0)
    ).sum()
    source_dead = np.isin(
        flows.source,
        np.fromiter(dead_satellites, dtype=np.int16) if dead_satellites else [],
    )
    landing_missing = np.asarray(
        [
            not (0 <= int(group) < len(flows.landing_groups))
            or not flows.landing_groups[int(group)]
            for group in flows.target_group
        ],
        dtype=bool,
    )
    failure_reason[source_dead] = "access_unavailable"
    failure_reason[~source_dead & landing_missing] = "landing_unavailable"

    original_qos = np.full_like(offered_mbps, np.inf)
    original_hops = np.full_like(offered_mbps, np.inf)
    original_delay_ms = np.full_like(offered_mbps, np.inf)
    original_qos[original_finite] = flow_qos[finite]
    original_hops[original_finite] = flow_hops[finite]
    original_delay_ms[original_finite] = flow_delay_ms[finite]
    total_offered_mbps = max(float(offered_mbps.sum()), 1e-15)
    total_served_mbps = float(served_mbps.sum())
    unserved = max(0.0, 1.0 - total_served_mbps / total_offered_mbps)
    fixed_path = (
        fixed_path_max_throughput(
            offered_mbps, eligible_indices, finite,
            flow_paths, flow_landing, config,
        )
        if compute_fixed_path_max
        else None
    )
    fixed_path_max_mbps = (
        float(fixed_path.maximum_mbps) if fixed_path is not None else float("nan")
    )
    admission_efficiency = (
        total_served_mbps / fixed_path_max_mbps
        if fixed_path_max_mbps > 0.0 else float("nan")
    )

    def rejected_fraction(reason: str) -> float:
        selected = failure_reason == reason
        rejected = float(
            (offered_mbps[selected] - served_mbps[selected]).sum()
        )
        return rejected / total_offered_mbps

    served_mask = served_mbps > 0.0
    weighted_hops = float(
        np.dot(served_mbps[served_mask], original_hops[served_mask])
    )
    weighted_delay_ms = float(
        np.dot(served_mbps[served_mask], original_delay_ms[served_mask])
    )
    qos = (
        float(
            np.dot(served_mbps[served_mask], original_qos[served_mask])
            / total_served_mbps
        )
        if total_served_mbps > 0.0
        else 0.0
    )

    node_load = np.zeros(N_SATS + 1, dtype=float)
    for (first, second), load in state.items():
        node_load[first] += load
        node_load[second] += load
    # 外部接口仍按原始聚合OD返回；内部微流只改变路径分配粒度。
    classes = max(1, int(config.routing_classes))
    if classes > 1:
        shape = (len(original_flows.weight), classes)
        aggregate_offered = offered_mbps.reshape(shape).sum(axis=1)
        aggregate_served = served_mbps.reshape(shape).sum(axis=1)
        served_parts = served_mbps.reshape(shape)

        def aggregate_metric(values: np.ndarray) -> np.ndarray:
            matrix = values.reshape(shape)
            finite_values = np.where(np.isfinite(matrix), matrix, 0.0)
            numerator = np.sum(served_parts * finite_values, axis=1)
            return np.divide(
                numerator,
                aggregate_served,
                out=np.full(len(aggregate_served), np.inf),
                where=aggregate_served > 0.0,
            )

        aggregate_reason = np.full(len(aggregate_served), "served", dtype="U32")
        reason_matrix = failure_reason.reshape(shape)
        rejected_matrix = (offered_mbps - served_mbps).reshape(shape)
        for index in np.flatnonzero(aggregate_served < aggregate_offered - 1e-12):
            by_reason: dict[str, float] = {}
            for reason, rejected in zip(reason_matrix[index], rejected_matrix[index]):
                by_reason[str(reason)] = by_reason.get(str(reason), 0.0) + float(rejected)
            aggregate_reason[index] = max(by_reason, key=by_reason.get)
        flow_evaluation = FlowEvaluation(
            offered_mbps=aggregate_offered,
            served_mbps=aggregate_served,
            qos_cost=aggregate_metric(original_qos),
            hops=aggregate_metric(original_hops),
            propagation_delay_ms=aggregate_metric(original_delay_ms),
            failure_reason=aggregate_reason,
        )
    else:
        flow_evaluation = FlowEvaluation(
            offered_mbps=offered_mbps,
            served_mbps=served_mbps,
            qos_cost=original_qos,
            hops=original_hops,
            propagation_delay_ms=original_delay_ms,
            failure_reason=failure_reason,
        )

    return ResilientEvaluation(
        unserved_fraction=float(unserved),
        realized_throughput_mbps=total_served_mbps,
        fixed_path_max_throughput_mbps=fixed_path_max_mbps,
        admission_efficiency=float(admission_efficiency),
        congestion_risk=float(link_risk + downlink_risk),
        isl_congestion_risk=float(link_risk),
        downlink_congestion_risk=float(downlink_risk),
        qos_cost=qos,
        edge_load_mbps=state,
        node_load_mbps=node_load,
        downlink_load_mbps=downlink_state,
        max_link_utilization=float(link_utilization.max(initial=0.0)),
        p95_link_utilization=float(np.percentile(link_utilization, 95))
        if link_utilization.size
        else 0.0,
        links_above_safe=int(np.sum(link_utilization > config.safe_utilization)),
        links_over_capacity=int(np.sum(link_utilization > 1.0)),
        max_downlink_utilization=float(downlink_utilization.max(initial=0.0)),
        average_hops=float(weighted_hops / max(total_served_mbps, 1e-15)),
        average_propagation_delay_ms=float(
            weighted_delay_ms / max(total_served_mbps, 1e-15)
        ),
        access_unavailable_fraction=rejected_fraction("access_unavailable"),
        landing_unavailable_fraction=rejected_fraction("landing_unavailable"),
        network_unreachable_fraction=rejected_fraction("network_unreachable"),
        isl_capacity_rejected_fraction=rejected_fraction("isl_capacity"),
        downlink_capacity_rejected_fraction=rejected_fraction("downlink_capacity"),
        admitted_edge_load_mbps=admitted_edges,
        admitted_downlink_load_mbps=admitted_downlink,
        flows=flow_evaluation,
        trace=FlowTrace(
            flow_id=np.arange(len(flow_paths), dtype=np.int32),
            # 微流拆分后按原始OD连续排列；路由器以相同取模规则分配ECMP类。
            route_class=(
                np.arange(len(flow_paths), dtype=np.int16) % max(classes, 1)
            ),
            source=np.asarray(eligible.source, dtype=np.int16),
            target_group=np.asarray(eligible.target_group, dtype=np.int16),
            offered_mbps=np.asarray(offered_mbps[eligible_indices], dtype=float),
            served_mbps=np.asarray(served_mbps[eligible_indices], dtype=float),
            failure_reason=np.asarray(failure_reason[eligible_indices]),
            paths=tuple(flow_paths),
            landing=np.asarray(flow_landing, dtype=np.int16),
            qos_cost=np.asarray(flow_qos, dtype=float),
            hops=np.asarray(flow_hops, dtype=float),
            propagation_delay_ms=np.asarray(flow_delay_ms, dtype=float),
        ),
        routing_snapshot=(
            RoutingSnapshot(final_graph, final_terminal.copy(), saved_trees)
            if capture_routing_state else None
        ),
    )
