"""用冻结BoundaryHop在Cluster局部评价候选，不触发全局重路由。"""

from __future__ import annotations

from dataclasses import dataclass
import heapq
import math

from src.XML_constellation.topology_pipeline.resilient.lhr.candidates import (
    HopCandidate,
)
from src.XML_constellation.topology_pipeline.resilient.lhr.clusters import (
    HopCluster,
)
from src.XML_constellation.topology_pipeline.resilient.lhr.state import HopState


Edge = tuple[int, int]


@dataclass(frozen=True)
class LocalCommodity:
    source: int
    destination_group: int
    traffic_mbps: float


@dataclass(frozen=True)
class LocalHopProblem:
    cluster_id: int
    nodes: frozenset[int]
    internal_edges: frozenset[Edge]
    boundary_edges: frozenset[Edge]
    commodities: tuple[LocalCommodity, ...]


@dataclass(frozen=True)
class LocalHopScore:
    baseline_hop_work: float
    candidate_hop_work: float
    net_hop_work_saving: float
    affected_traffic_mbps: float


def _pair(first: int, second: int) -> Edge:
    return tuple(sorted((int(first), int(second))))


def _adjacency(edges: set[Edge]) -> dict[int, set[int]]:
    result: dict[int, set[int]] = {}
    for first, second in edges:
        result.setdefault(first, set()).add(second)
        result.setdefault(second, set()).add(first)
    return result


def build_local_hop_problem(
    cluster: HopCluster,
    state: HopState,
    current_edges: set[Edge],
    *,
    halo_hops: int = 1,
) -> LocalHopProblem:
    """聚合首次进入局部图的微流，避免沿同一路径重复计算流量。"""
    graph = _adjacency(current_edges)
    nodes = set(cluster.members)
    frontier = set(nodes)
    for _ in range(max(0, int(halo_hops))):
        frontier = {
            neighbor for node in frontier for neighbor in graph.get(node, ())
            if neighbor not in nodes
        }
        nodes.update(frontier)
        if not frontier:
            break
    internal = {
        edge for edge in current_edges if edge[0] in nodes and edge[1] in nodes
    }
    boundary = {
        edge for edge in current_edges if (edge[0] in nodes) != (edge[1] in nodes)
    }
    aggregated: dict[tuple[int, int], float] = {}
    for path in state.paths:
        entry = next((node for node in path.nodes if node in nodes), None)
        if entry is None:
            continue
        key = int(entry), int(path.destination_group)
        aggregated[key] = aggregated.get(key, 0.0) + path.traffic_mbps
    commodities = tuple(
        LocalCommodity(source, group, amount)
        for (source, group), amount in sorted(aggregated.items())
    )
    return LocalHopProblem(
        cluster_id=cluster.id,
        nodes=frozenset(nodes),
        internal_edges=frozenset(internal),
        boundary_edges=frozenset(boundary),
        commodities=commodities,
    )


def refresh_local_hop_problem(
    problem: LocalHopProblem,
    current_edges: set[Edge],
) -> LocalHopProblem:
    """固定节点、commodity和边界语义，只刷新当前拓扑中的边。

    多轮优化不能重新扩张halo，否则相邻轮次的HopWork统计范围不同，残余
    收益将不可比较。
    """
    nodes = problem.nodes
    return LocalHopProblem(
        cluster_id=problem.cluster_id,
        nodes=nodes,
        internal_edges=frozenset(
            edge for edge in current_edges
            if edge[0] in nodes and edge[1] in nodes
        ),
        boundary_edges=frozenset(
            edge for edge in current_edges
            if (edge[0] in nodes) != (edge[1] in nodes)
        ),
        commodities=problem.commodities,
    )


def _remaining_hops(
    problem: LocalHopProblem,
    state: HopState,
    internal_edges: set[Edge],
    boundary_edges: set[Edge],
    group: int,
) -> dict[int, float]:
    """从本地落地点和冻结边界代价反向运行多源Dijkstra。"""
    adjacency = _adjacency(internal_edges)
    distance = {node: math.inf for node in problem.nodes}
    queue: list[tuple[float, int]] = []
    for node in problem.nodes:
        if float(state.tree_hops[node, group]) == 0.0:
            distance[node] = 0.0
            heapq.heappush(queue, (0.0, node))
    for first, second in boundary_edges:
        inside, outside = (first, second) if first in problem.nodes else (second, first)
        external = float(state.tree_hops[outside, group])
        internal = float(state.tree_hops[inside, group])
        # 只接受沿基线势能下降的出口，降低冻结外部路径重新进入Cluster的风险。
        if not math.isfinite(external) or external >= internal:
            continue
        value = 1.0 + external
        if value < distance[inside]:
            distance[inside] = value
            heapq.heappush(queue, (value, inside))
    while queue:
        value, node = heapq.heappop(queue)
        if value != distance[node]:
            continue
        for neighbor in adjacency.get(node, ()):
            proposal = value + 1.0
            if proposal < distance[neighbor]:
                distance[neighbor] = proposal
                heapq.heappush(queue, (proposal, neighbor))
    return distance


def evaluate_local_hop_candidate(
    problem: LocalHopProblem,
    state: HopState,
    candidate: HopCandidate,
) -> LocalHopScore:
    """兼容单次调用；批量候选应复用``LocalHopEvaluator``的基线缓存。"""
    return LocalHopEvaluator(problem, state).score(candidate)


class LocalHopEvaluator:
    """一个Cluster的局部评价器；基线距离表只计算一次。"""

    def __init__(self, problem: LocalHopProblem, state: HopState):
        self.problem = problem
        self.state = state
        self.groups = {commodity.destination_group for commodity in problem.commodities}
        self.baseline_internal = set(problem.internal_edges)
        self.baseline_boundary = set(problem.boundary_edges)
        self.baseline_tables = {
            group: _remaining_hops(
                problem, state, self.baseline_internal,
                self.baseline_boundary, group,
            ) for group in self.groups
        }
        self.baseline_work = 0.0
        for commodity in problem.commodities:
            value = self.baseline_tables[commodity.destination_group].get(
                commodity.source, math.inf
            )
            if math.isfinite(value):
                self.baseline_work += commodity.traffic_mbps * value

    def score(self, candidate: HopCandidate) -> LocalHopScore:
        """在相同commodity与冻结边界上计算一个候选的净hop-work收益。"""
        problem, state = self.problem, self.state
        candidate_internal = set(self.baseline_internal)
        candidate_boundary = set(self.baseline_boundary)
        for edge in candidate.move.removals:
            candidate_internal.discard(edge)
            candidate_boundary.discard(edge)
        for edge in candidate.move.additions:
            if edge[0] in problem.nodes and edge[1] in problem.nodes:
                candidate_internal.add(edge)
            elif (edge[0] in problem.nodes) != (edge[1] in problem.nodes):
                candidate_boundary.add(edge)

        candidate_tables = {
            group: _remaining_hops(
                problem, state, candidate_internal, candidate_boundary, group
            ) for group in self.groups
        }
        candidate_work = affected = 0.0
        for commodity in problem.commodities:
            baseline = self.baseline_tables[commodity.destination_group].get(
                commodity.source, math.inf
            )
            candidate_hops = candidate_tables[commodity.destination_group].get(
                commodity.source, math.inf
            )
            if not math.isfinite(baseline):
                continue
            if not math.isfinite(candidate_hops):
                candidate_hops = baseline + float(len(problem.nodes))
            candidate_work += commodity.traffic_mbps * candidate_hops
            if abs(candidate_hops - baseline) > 1e-12:
                affected += commodity.traffic_mbps
        return LocalHopScore(
            baseline_hop_work=float(self.baseline_work),
            candidate_hop_work=float(candidate_work),
            net_hop_work_saving=float(self.baseline_work - candidate_work),
            affected_traffic_mbps=float(affected),
        )
