"""生成并解释 LHR 的 Add 与 One-Replace 跳数候选。"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math

import numpy as np

from src.XML_constellation.constellation_traffic.ground_demand.pipeline_config import N_SATS
from src.XML_constellation.topology_pipeline.common.topology_candidates import _ns_edges
from src.XML_constellation.topology_pipeline.resilient.optimizer import RepairMove, apply_moves
from src.XML_constellation.topology_pipeline.resilient.lhr.clusters import HopCluster
from src.XML_constellation.topology_pipeline.resilient.lhr.state import HopState


Edge = tuple[int, int]
CandidateKey = tuple[frozenset[Edge], frozenset[Edge]]


@dataclass(frozen=True)
class HopKeepValue:
    edge: Edge
    hop_damage: float
    traffic_mbps: float
    fixed: bool
    bridge: bool

    @property
    def removable(self) -> bool:
        return not self.fixed and not self.bridge and math.isfinite(self.hop_damage)


@dataclass(frozen=True)
class HopCandidate:
    move: RepairMove
    source: int
    target: int
    destination_groups: tuple[int, ...]
    affected_traffic_mbps: float
    analytic_hop_work_saving: float
    removed_hop_damage: float
    net_analytic_saving: float
    supporting_clusters: tuple[int, ...] = ()
    proposal_evidence: tuple["ProposalEvidence", ...] = ()


@dataclass(frozen=True)
class ProposalEvidence:
    """同一拓扑动作可由不同Cluster、不同流量方向独立支持。"""

    cluster_id: int
    source: int
    target: int
    destination_groups: tuple[int, ...]
    affected_traffic_mbps: float
    analytic_hop_work_saving: float


def _pair(first: int, second: int) -> Edge:
    return tuple(sorted((int(first), int(second))))


def candidate_action_key(candidate: HopCandidate) -> CandidateKey:
    """返回与提出者和分数无关的规范化拓扑动作键。"""
    return candidate.move.additions, candidate.move.removals


def _network_state(edges: set[Edge]):
    degree = np.zeros(N_SATS + 1, dtype=np.int8)
    incident = {node: [] for node in range(1, N_SATS + 1)}
    neighbors = {node: set() for node in range(1, N_SATS + 1)}
    for first, second in edges:
        degree[first] += 1
        degree[second] += 1
        incident[first].append((first, second))
        incident[second].append((first, second))
        neighbors[first].add(second)
        neighbors[second].add(first)
    return degree, incident, neighbors


def _bridges(edges: set[Edge]) -> set[Edge]:
    """迭代Tarjan，保护删除后会破坏连通性的旧边。"""
    adjacency = [[] for _ in range(N_SATS + 1)]
    for first, second in edges:
        adjacency[first].append(second)
        adjacency[second].append(first)
    order = np.full(N_SATS + 1, -1, dtype=int)
    low = np.zeros(N_SATS + 1, dtype=int)
    parent = np.zeros(N_SATS + 1, dtype=int)
    found: set[Edge] = set()
    counter = 0
    for root in range(1, N_SATS + 1):
        if order[root] >= 0 or not adjacency[root]:
            continue
        order[root] = low[root] = counter
        counter += 1
        stack = [(root, 0)]
        while stack:
            node, index = stack[-1]
            if index < len(adjacency[node]):
                neighbor = adjacency[node][index]
                stack[-1] = (node, index + 1)
                if neighbor == parent[node]:
                    continue
                if order[neighbor] < 0:
                    parent[neighbor] = node
                    order[neighbor] = low[neighbor] = counter
                    counter += 1
                    stack.append((neighbor, 0))
                else:
                    low[node] = min(low[node], order[neighbor])
                continue
            stack.pop()
            ancestor = int(parent[node])
            if ancestor:
                low[ancestor] = min(low[ancestor], low[node])
                if low[node] > order[ancestor]:
                    found.add(_pair(ancestor, node))
    return found


def compute_hop_keep_values(
    edges: set[Edge],
    state: HopState,
    protected_edges: frozenset[Edge] = frozenset(),
) -> dict[Edge, HopKeepValue]:
    """估计删除旧边的hop损失；同一episode中新建的边可暂时保护。"""
    fixed = ({_pair(*edge) for edge in _ns_edges()} | set(protected_edges)) & edges
    bridges = _bridges(edges)
    _degree, _incident, neighbors = _network_state(edges)
    by_direction: dict[tuple[int, int], list[tuple[int, float]]] = {}
    for (first, second, group), amount in state.directed_edge_traffic.items():
        by_direction.setdefault((first, second), []).append((group, amount))
    result = {}
    for edge in edges:
        first, second = edge
        total_traffic = damage = 0.0
        for upstream, downstream in ((first, second), (second, first)):
            for group, amount in by_direction.get((upstream, downstream), ()):
                amount = float(amount)
                current = 1.0 + float(state.tree_hops[downstream, group])
                alternatives = [
                    1.0 + float(state.tree_hops[node, group])
                    for node in neighbors[upstream] if node != downstream
                    and np.isfinite(state.tree_hops[node, group])
                ]
                alternative = min(alternatives, default=current + 4.0)
                total_traffic += amount
                damage += amount * (1.0 + max(alternative - current, 0.0))
        is_fixed, is_bridge = edge in fixed, edge in bridges
        result[edge] = HopKeepValue(
            edge=edge,
            hop_damage=float("inf") if is_fixed or is_bridge else float(damage),
            traffic_mbps=float(total_traffic),
            fixed=is_fixed,
            bridge=is_bridge,
        )
    return result


def _shortcut_gain(
    state: HopState,
    source: int,
    target: int,
    top_groups: int,
    current_hops: dict[int, dict[int, float]] | None = None,
) -> tuple[tuple[int, ...], float, float]:
    groups = []
    traffic = saving = 0.0
    for group in state.important_groups(source, top_groups):
        table = None if current_hops is None else current_hops.get(int(group))
        current = float(
            state.remaining_hops[source, group]
            if table is None else table.get(int(source), math.inf)
        )
        continuation = float(
            state.tree_hops[target, group]
            if table is None else table.get(int(target), math.inf)
        )
        if not np.isfinite(current) or not np.isfinite(continuation):
            continue
        hop_saving = max(current - 1.0 - continuation, 0.0)
        if hop_saving <= 0.0:
            continue
        amount = float(state.destination_traffic[source, group])
        groups.append(int(group))
        traffic += amount
        saving += amount * hop_saving
    return tuple(groups), traffic, saving


def refresh_hop_candidate(
    candidate: HopCandidate,
    state: HopState,
    current_edges: set[Edge],
    dead_satellites: frozenset[int],
    keep_values: dict[Edge, HopKeepValue],
    remaining_hops_by_cluster: dict[int, dict[int, dict[int, float]]],
    *,
    top_groups: int = 8,
) -> tuple[HopCandidate | None, str]:
    """在不改变动作集合的前提下，用当前局部势能刷新候选价值。

    该函数专用于Residual-only消融：动作仍来自第一轮，但分数、合法性和
    owner同意必须反映提交第一批move后的当前拓扑。
    """
    if apply_moves(current_edges, (candidate.move,), dead_satellites) is None:
        return None, "topology_invalid"
    damage = 0.0
    for edge in candidate.move.removals:
        keep = keep_values.get(edge)
        if keep is None:
            return None, "removed_edge_missing"
        if not keep.removable:
            return None, "protected_edge"
        damage += float(keep.hop_damage)

    evidence = candidate.proposal_evidence or (ProposalEvidence(
        cluster_id=int(candidate.move.cluster_id),
        source=int(candidate.source),
        target=int(candidate.target),
        destination_groups=candidate.destination_groups,
        affected_traffic_mbps=float(candidate.affected_traffic_mbps),
        analytic_hop_work_saving=float(candidate.analytic_hop_work_saving),
    ),)
    refreshed = []
    for row in evidence:
        groups, traffic, gain = _shortcut_gain(
            state, row.source, row.target, top_groups,
            remaining_hops_by_cluster.get(int(row.cluster_id)),
        )
        if gain > damage + 1e-12:
            refreshed.append(ProposalEvidence(
                cluster_id=int(row.cluster_id),
                source=int(row.source),
                target=int(row.target),
                destination_groups=groups,
                affected_traffic_mbps=float(traffic),
                analytic_hop_work_saving=float(gain),
            ))
    if not refreshed:
        return None, "nonpositive_residual_gain"
    winner = max(
        refreshed,
        key=lambda row: (row.analytic_hop_work_saving, -row.cluster_id),
    )
    gain = float(winner.analytic_hop_work_saving)
    move = replace(
        candidate.move,
        proxy_gain=gain - damage,
        cluster_id=int(winner.cluster_id),
    )
    return replace(
        candidate,
        move=move,
        source=int(winner.source),
        target=int(winner.target),
        destination_groups=winner.destination_groups,
        affected_traffic_mbps=float(winner.affected_traffic_mbps),
        analytic_hop_work_saving=gain,
        removed_hop_damage=damage,
        net_analytic_saving=gain - damage,
        supporting_clusters=tuple(sorted(row.cluster_id for row in refreshed)),
        proposal_evidence=tuple(refreshed),
    ), "refreshed"


def generate_hop_candidates(
    clusters: list[HopCluster],
    state: HopState,
    feasible_targets: dict[int, tuple[int, ...]],
    current_edges: set[Edge],
    dead_satellites: frozenset[int],
    *,
    sources_per_cluster: int = 8,
    targets_per_source: int = 16,
    removals_per_full_endpoint: int = 2,
    top_groups: int = 8,
    source_owner_by_node: dict[int, int] | None = None,
    keep_values: dict[Edge, HopKeepValue] | None = None,
    remaining_hops_by_cluster: dict[
        int, dict[int, dict[int, float]]
    ] | None = None,
) -> list[HopCandidate]:
    """只保留正收益候选；多轮模式可注入当前局部remaining hops。"""
    degree, incident, _neighbors = _network_state(current_edges)
    keep = keep_values or compute_hop_keep_values(current_edges, state)
    unique: dict[tuple[frozenset[Edge], frozenset[Edge]], HopCandidate] = {}
    for cluster in clusters:
        current_hops = (
            None if remaining_hops_by_cluster is None
            else remaining_hops_by_cluster.get(int(cluster.id))
        )
        source_pool = {
            cluster.seed, *cluster.traffic_path_nodes, *cluster.shared_intent_nodes
        }
        if source_owner_by_node is not None:
            source_pool = {
                node for node in source_pool
                if source_owner_by_node.get(int(node)) == cluster.id
            }
        def source_work(node: int) -> float:
            if current_hops is None:
                return float(state.hop_work[node])
            return float(sum(
                state.destination_traffic[node, group] * table.get(node, math.inf)
                for group, table in current_hops.items()
                if state.destination_traffic[node, group] > 0.0
                and math.isfinite(table.get(node, math.inf))
            ))

        sources = sorted(
            source_pool, key=lambda node: (-source_work(int(node)), node)
        )[: max(1, int(sources_per_cluster))]
        members = set(cluster.members)
        for source in sources:
            target_rows = []
            for target in feasible_targets.get(source, ()):
                if target not in members:
                    continue
                groups, traffic, gain = _shortcut_gain(
                    state, source, target, top_groups, current_hops
                )
                if gain > 0.0:
                    target_rows.append((gain, int(target), groups, traffic))
            for gain, target, groups, traffic in sorted(
                target_rows, key=lambda row: (-row[0], row[1])
            )[: max(1, int(targets_per_source))]:
                new_edge = _pair(source, target)
                free_source, free_target = degree[source] < 4, degree[target] < 4
                if free_source and free_target:
                    removals: list[Edge | None] = [None]
                elif free_source != free_target:
                    full = target if free_source else source
                    removable = [edge for edge in incident[full] if keep[edge].removable]
                    removals = sorted(
                        removable, key=lambda edge: (keep[edge].hop_damage, edge)
                    )[: max(1, int(removals_per_full_endpoint))]
                else:
                    continue
                for removed in removals:
                    damage = 0.0 if removed is None else float(keep[removed].hop_damage)
                    net = float(gain - damage)
                    if net <= 0.0:
                        continue
                    move = RepairMove(
                        additions=frozenset((new_edge,)),
                        removals=frozenset() if removed is None else frozenset((removed,)),
                        proxy_gain=net,
                        kind="add" if removed is None else "one_replace",
                        cluster_id=cluster.id,
                    )
                    if apply_moves(current_edges, (move,), dead_satellites) is None:
                        continue
                    candidate = HopCandidate(
                        move=move, source=source, target=target,
                        destination_groups=groups,
                        affected_traffic_mbps=float(traffic),
                        analytic_hop_work_saving=float(gain),
                        removed_hop_damage=damage,
                        net_analytic_saving=net,
                        supporting_clusters=(int(cluster.id),),
                        proposal_evidence=(ProposalEvidence(
                            cluster_id=int(cluster.id), source=int(source), target=int(target),
                            destination_groups=groups,
                            affected_traffic_mbps=float(traffic),
                            analytic_hop_work_saving=float(gain),
                        ),),
                    )
                    key = move.additions, move.removals
                    previous = unique.get(key)
                    if previous is None:
                        unique[key] = candidate
                        continue
                    support = tuple(sorted(set(
                        previous.supporting_clusters + candidate.supporting_clusters
                    )))
                    evidence = previous.proposal_evidence + tuple(
                        row for row in candidate.proposal_evidence
                        if row not in previous.proposal_evidence
                    )
                    winner = (
                        candidate if net > previous.net_analytic_saving else previous
                    )
                    unique[key] = replace(
                        winner, supporting_clusters=support,
                        proposal_evidence=evidence,
                    )
    return sorted(
        unique.values(),
        key=lambda candidate: (-candidate.net_analytic_saving, candidate.source, candidate.target),
    )
