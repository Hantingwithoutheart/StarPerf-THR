"""构造由 Destination Potential 与边际 HopWork 覆盖驱动的 LHR Cluster。"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Literal

import numpy as np

from src.XML_constellation.topology_pipeline.resilient.lhr.coverage import (
    HopWorkCoverage,
    build_hopwork_coverage,
    marginal_coverage_gain,
    total_network_hopwork,
    update_covered,
)
from src.XML_constellation.topology_pipeline.resilient.lhr.state import HopState


ClusterSelectionMode = Literal["top_hop_work", "marginal_coverage"]


@dataclass(frozen=True)
class HopCluster:
    id: int
    seed: int
    traffic_path_nodes: tuple[int, ...]
    shared_intent_nodes: tuple[int, ...]
    shortcut_nodes: tuple[int, ...]
    members: tuple[int, ...]
    covered_hop_work: float
    coverage: HopWorkCoverage = field(default_factory=HopWorkCoverage)
    marginal_covered_hop_work: float = 0.0
    cumulative_coverage_fraction: float = 0.0
    provisional_rank: int = -1


@dataclass(frozen=True)
class HopClusterSelection:
    clusters: tuple[HopCluster, ...]
    diagnostics: dict


def _destination_overlap(state: HopState, first: int, second: int) -> float:
    a = state.destination_traffic[int(first)]
    b = state.destination_traffic[int(second)]
    denominator = min(float(a.sum()), float(b.sum()))
    return float(np.minimum(a, b).sum() / denominator) if denominator > 0.0 else 0.0


def _path_node_scores(state: HopState, seed: int, groups: set[int]) -> dict[int, float]:
    """统计与种子共处同一基线目的路径的节点及其流量强度。"""
    scores: dict[int, float] = {}
    for path in state.paths:
        if path.destination_group not in groups or seed not in path.nodes:
            continue
        for node in path.nodes:
            scores[node] = scores.get(node, 0.0) + path.traffic_mbps
    scores.pop(seed, None)
    return scores


def _shortcut_score(
    state: HopState,
    sources: tuple[int, ...],
    target: int,
    top_groups: int,
) -> float:
    value = 0.0
    for source in sources:
        for group in state.important_groups(source, top_groups):
            current = float(state.remaining_hops[source, group])
            continuation = float(state.tree_hops[target, group])
            if np.isfinite(current) and np.isfinite(continuation):
                amount = float(state.destination_traffic[source, group])
                value += amount * max(current - 1.0 - continuation, 0.0)
    return value


def _attach_coverage(cluster: HopCluster, state: HopState, top_groups: int) -> HopCluster:
    groups = state.important_groups(cluster.seed, top_groups)
    return replace(
        cluster,
        # 当前阶段只让种子声明优化责任；路径、共享意图和shortcut节点均是Context。
        coverage=build_hopwork_coverage(state, (cluster.seed,), groups),
    )


def _provisional_cluster(
    state: HopState,
    feasible_targets: dict[int, tuple[int, ...]],
    seed: int,
    max_satellites: int,
    top_groups: int,
    *,
    allowed_members: np.ndarray | None = None,
) -> HopCluster | None:
    """围绕一个种子构造 Cluster；``allowed_members`` 仅用于兼容旧选择器。"""
    groups = set(state.important_groups(seed, top_groups))
    if not groups:
        return None
    allowed = (
        (lambda node: bool(allowed_members[int(node)]))
        if allowed_members is not None else (lambda _node: True)
    )
    path_budget = max(2, int(max_satellites) // 2)
    shared_budget = max(1, int(max_satellites) // 4)
    path_scores = _path_node_scores(state, seed, groups)
    path_nodes = [
        node for node, _score in sorted(
            path_scores.items(), key=lambda item: (-item[1], item[0])
        )
        if allowed(node)
    ][:path_budget]

    selected = {seed, *path_nodes}
    positive = np.flatnonzero(state.hop_work[1:] > 0.0) + 1
    shared_rows = []
    for raw_node in positive:
        node = int(raw_node)
        if node in selected or not allowed(node):
            continue
        overlap = _destination_overlap(state, seed, node)
        if overlap > 0.05:
            shared_rows.append((overlap * float(state.hop_work[node]), node))
    shared_nodes = [
        node for _score, node in sorted(shared_rows, reverse=True)[:shared_budget]
    ]
    selected.update(shared_nodes)

    shortcut_scores: dict[int, float] = {}
    for source in tuple(sorted(selected)):
        for target in feasible_targets.get(source, ()):
            if target in selected or not allowed(target):
                continue
            shortcut_scores[target] = max(
                shortcut_scores.get(target, 0.0),
                _shortcut_score(state, (source,), target, top_groups),
            )
    remaining = max(0, int(max_satellites) - len(selected))
    shortcut_nodes = [
        node for node, score in sorted(
            shortcut_scores.items(), key=lambda item: (-item[1], item[0])
        )
        if score > 0.0
    ][:remaining]
    selected.update(shortcut_nodes)
    members = tuple(sorted(selected))
    if len(members) < 2:
        return None
    return _attach_coverage(HopCluster(
        id=-1,
        seed=int(seed),
        traffic_path_nodes=tuple(sorted(path_nodes)),
        shared_intent_nodes=tuple(sorted(shared_nodes)),
        shortcut_nodes=tuple(sorted(shortcut_nodes)),
        members=members,
        covered_hop_work=float(state.hop_work[list(members)].sum()),
    ), state, top_groups)


def _node_jaccard(first: HopCluster, second: HopCluster) -> float:
    a, b = set(first.members), set(second.members)
    return len(a & b) / len(a | b) if a or b else 0.0


def _selection_diagnostics(
    mode: ClusterSelectionMode,
    provisional_count: int,
    clusters: list[HopCluster],
    total_hopwork: float,
) -> dict:
    memberships = [node for cluster in clusters for node in cluster.members]
    counts: dict[int, int] = {}
    for node in memberships:
        counts[node] = counts.get(node, 0) + 1
    covered: dict[tuple[int, int, int], float] = {}
    for cluster in clusters:
        update_covered(covered, cluster.coverage)
    covered_value = float(sum(covered.values()))
    return {
        "selection_mode": mode,
        "provisional_cluster_count": int(provisional_count),
        "final_cluster_count": len(clusters),
        "cluster_sizes": [len(cluster.members) for cluster in clusters],
        "membership_positions": len(memberships),
        "unique_satellites": len(counts),
        "duplicated_satellites": sum(value > 1 for value in counts.values()),
        "maximum_membership": max(counts.values(), default=0),
        "covered_hop_work": covered_value,
        "network_hop_work": float(total_hopwork),
        "coverage_fraction": float(covered_value / max(total_hopwork, 1e-12)),
        "marginal_hop_work": [float(c.marginal_covered_hop_work) for c in clusters],
        "cumulative_coverage_fraction": [
            float(c.cumulative_coverage_fraction) for c in clusters
        ],
    }


def _top_hop_work_selection(
    state: HopState,
    feasible_targets: dict[int, tuple[int, ...]],
    max_clusters: int,
    max_satellites: int,
    max_memberships: int,
    top_groups: int,
) -> HopClusterSelection:
    """保留原 LHR 的顺序选择行为，用作严格基线。"""
    positive = np.flatnonzero(state.hop_work[1:] > 0.0) + 1
    seed_order = positive[np.argsort(state.hop_work[positive])[::-1]]
    membership = np.zeros(len(state.hop_work), dtype=np.int16)
    clusters: list[HopCluster] = []
    covered: dict[tuple[int, int, int], float] = {}
    total = total_network_hopwork(state)
    attempted = 0
    for raw_seed in seed_order:
        if len(clusters) >= int(max_clusters):
            break
        seed = int(raw_seed)
        if membership[seed] >= int(max_memberships):
            continue
        attempted += 1
        cluster = _provisional_cluster(
            state, feasible_targets, seed, max_satellites, top_groups,
            allowed_members=membership < int(max_memberships),
        )
        if cluster is None or any(_node_jaccard(cluster, old) > 0.80 for old in clusters):
            continue
        marginal = marginal_coverage_gain(cluster.coverage, covered)
        update_covered(covered, cluster.coverage)
        for node in cluster.members:
            membership[node] += 1
        clusters.append(replace(
            cluster,
            id=len(clusters),
            provisional_rank=attempted - 1,
            marginal_covered_hop_work=float(marginal),
            cumulative_coverage_fraction=float(sum(covered.values()) / max(total, 1e-12)),
        ))
    return HopClusterSelection(
        tuple(clusters),
        _selection_diagnostics("top_hop_work", attempted, clusters, total),
    )


def _marginal_coverage_selection(
    state: HopState,
    feasible_targets: dict[int, tuple[int, ...]],
    max_clusters: int,
    max_satellites: int,
    max_memberships: int,
    top_groups: int,
    provisional_multiplier: int,
    minimum_marginal_fraction: float,
) -> HopClusterSelection:
    positive = np.flatnonzero(state.hop_work[1:] > 0.0) + 1
    seed_order = positive[np.argsort(state.hop_work[positive])[::-1]]
    pool_limit = max(int(max_clusters), int(max_clusters) * int(provisional_multiplier))
    pool = []
    for rank, raw_seed in enumerate(seed_order[:pool_limit]):
        cluster = _provisional_cluster(
            state, feasible_targets, int(raw_seed), max_satellites, top_groups
        )
        if cluster is not None:
            pool.append(replace(cluster, provisional_rank=rank))

    selected: list[HopCluster] = []
    covered: dict[tuple[int, int, int], float] = {}
    total = total_network_hopwork(state)
    remaining = list(pool)
    threshold = max(0.0, float(minimum_marginal_fraction)) * total
    while remaining and len(selected) < int(max_clusters):
        eligible = [
            cluster for cluster in remaining
            if not any(_node_jaccard(cluster, old) > 0.80 for old in selected)
        ]
        if not eligible:
            break
        best = min(
            eligible,
            key=lambda cluster: (
                -marginal_coverage_gain(cluster.coverage, covered),
                -cluster.coverage.total,
                -float(state.hop_work[cluster.seed]),
                cluster.seed,
            ),
        )
        marginal = marginal_coverage_gain(best.coverage, covered)
        if marginal <= threshold:
            break
        update_covered(covered, best.coverage)
        selected.append(replace(
            best,
            id=len(selected),
            marginal_covered_hop_work=float(marginal),
            cumulative_coverage_fraction=float(sum(covered.values()) / max(total, 1e-12)),
        ))
        remaining.remove(best)

    diagnostics = _selection_diagnostics(
        "marginal_coverage", len(pool), selected, total
    )
    diagnostics["provisional_pool_limit"] = pool_limit
    diagnostics["minimum_marginal_fraction"] = float(minimum_marginal_fraction)
    diagnostics["membership_policy"] = "context_overlap_allowed"
    return HopClusterSelection(tuple(selected), diagnostics)


def select_hop_clusters(
    state: HopState,
    feasible_targets: dict[int, tuple[int, ...]],
    *,
    max_clusters: int = 16,
    max_satellites: int = 32,
    max_memberships: int = 2,
    top_groups: int = 8,
    selection_mode: ClusterSelectionMode = "marginal_coverage",
    provisional_multiplier: int = 3,
    minimum_marginal_fraction: float = 0.0,
) -> HopClusterSelection:
    """选择最终 Cluster，并返回完整覆盖诊断。"""
    if selection_mode == "top_hop_work":
        return _top_hop_work_selection(
            state, feasible_targets, max_clusters, max_satellites,
            max_memberships, top_groups,
        )
    if selection_mode == "marginal_coverage":
        return _marginal_coverage_selection(
            state, feasible_targets, max_clusters, max_satellites,
            max_memberships, top_groups, provisional_multiplier,
            minimum_marginal_fraction,
        )
    raise ValueError(f"未知 Cluster 选择模式：{selection_mode}")


def build_hop_clusters(
    state: HopState,
    feasible_targets: dict[int, tuple[int, ...]],
    **kwargs,
) -> list[HopCluster]:
    """兼容旧调用方；新代码应优先使用 ``select_hop_clusters``。"""
    kwargs.setdefault("selection_mode", "top_hop_work")
    return list(select_hop_clusters(state, feasible_targets, **kwargs).clusters)
