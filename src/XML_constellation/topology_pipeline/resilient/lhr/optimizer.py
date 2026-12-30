"""Destination-Potential Hop Rewiring 的完整在线优化流程。

本流程只读取一次基线路由快照；候选生成、局部评价和冲突仲裁均不会调用
Unified Routing。调用方可以在拓扑提交后额外运行一次全局路由用于实验测量。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import time
from typing import Callable, Literal

import numpy as np

from src.XML_constellation.topology_pipeline.resilient.optimizer import apply_moves
from src.XML_constellation.topology_pipeline.resilient.lhr.candidates import (
    CandidateKey,
    HopCandidate,
    candidate_action_key,
    compute_hop_keep_values,
    generate_hop_candidates,
    refresh_hop_candidate,
)
from src.XML_constellation.topology_pipeline.resilient.lhr.clusters import (
    ClusterSelectionMode,
    HopCluster,
    select_hop_clusters,
)
from src.XML_constellation.topology_pipeline.resilient.lhr.diagnostics import (
    build_hop_diagnostics,
)
from src.XML_constellation.topology_pipeline.resilient.lhr.state import (
    HopState,
    extract_hop_state,
)
from src.XML_constellation.topology_pipeline.resilient.lhr.local_evaluator import (
    LocalHopProblem,
    LocalHopEvaluator,
    LocalHopScore,
    build_local_hop_problem,
    refresh_local_hop_problem,
)
from src.XML_constellation.topology_pipeline.resilient.lhr.ownership import (
    approve_owned_candidates,
    assign_core_ownership,
)
from src.XML_constellation.topology_pipeline.resilient.lhr.round_diagnostics import (
    action_fingerprint,
    classify_round_transition,
    selected_fingerprint,
)
from src.XML_constellation.topology_pipeline.resilient.lhr.physical_neighbors import (
    build_feasible_endpoint_index,
)
from src.XML_constellation.topology_pipeline.resilient.traffic_model import ResilientEvaluation


Edge = tuple[int, int]
OwnershipMode = Literal["none", "core_context", "core_context_self"]
CandidateUpdateMode = Literal["regenerate", "reuse_initial"]

# 独立20时隙验证后冻结的LHR Hop阶段默认配置。
ADAPTIVE_ROUND_BUDGETS = (8, 8, 8)
ADAPTIVE_EPSILON_ROUND = 0.10
ADAPTIVE_MIN_REMAINING_CANDIDATES = 4


@dataclass(frozen=True)
class SelectedHopMove:
    candidate: HopCandidate
    local_score: LocalHopScore
    round_index: int = 1

    def to_dict(self) -> dict:
        return {
            "round_index": self.round_index,
            "cluster_id": self.candidate.move.cluster_id,
            "kind": self.candidate.move.kind,
            "source": self.candidate.source,
            "target": self.candidate.target,
            "additions": [list(edge) for edge in sorted(self.candidate.move.additions)],
            "removals": [list(edge) for edge in sorted(self.candidate.move.removals)],
            "destination_groups": list(self.candidate.destination_groups),
            "supporting_clusters": list(self.candidate.supporting_clusters),
            "proposal_evidence": [asdict(row) for row in self.candidate.proposal_evidence],
            "analytic_hop_work_saving": self.candidate.analytic_hop_work_saving,
            "removed_hop_damage": self.candidate.removed_hop_damage,
            "local_score": asdict(self.local_score),
        }


@dataclass(frozen=True)
class HopRewiringResult:
    edges: np.ndarray
    state: HopState
    clusters: tuple[HopCluster, ...]
    candidates: tuple[HopCandidate, ...]
    selected: tuple[SelectedHopMove, ...]
    diagnostics: dict
    timings: dict[str, float]

    def summary(self) -> dict:
        return {
            "cluster_count": len(self.clusters),
            "candidate_count": len(self.candidates),
            "selected_count": len(self.selected),
            "selected_local_hop_work_saving": float(sum(
                row.local_score.net_hop_work_saving for row in self.selected
            )),
            "control_state_bytes": self.state.control_state_bytes,
            "cluster_sizes": [len(cluster.members) for cluster in self.clusters],
            "selected_moves": [row.to_dict() for row in self.selected],
            "diagnostics": self.diagnostics,
            "timings": self.timings,
        }


@dataclass(frozen=True)
class HopOptimizationContext:
    """同一场景不同Cluster预算可以共享的只读基线状态。"""

    edges: frozenset[Edge]
    state: HopState
    feasible_targets: dict[int, tuple[int, ...]]
    preparation_seconds: float


@dataclass(frozen=True)
class HopCandidateSelectionContext:
    """实验评分器能够看到的固定候选池。

    ``local_positive`` 是正式 LHR 使用的 Pool A；``evaluator_replacement``
    只移除 proposer 的局部正收益门，其他物理、所有权与同意约束不变。
    回调只能重新排序或过滤候选，不能生成新候选。
    """

    round_index: int
    round_start_edges: frozenset[Edge]
    local_positive: tuple[tuple[float, HopCandidate, LocalHopScore], ...]
    evaluator_replacement: tuple[
        tuple[float, HopCandidate, LocalHopScore], ...
    ]


CandidateSelector = Callable[
    [HopCandidateSelectionContext],
    list[tuple[float, HopCandidate, LocalHopScore]],
]


def prepare_hop_context(
    positions: np.ndarray,
    baseline_edges: np.ndarray,
    baseline_evaluation: ResilientEvaluation,
    dead_satellites: frozenset[int],
) -> HopOptimizationContext:
    """一次性提取流量状态并建立物理端点索引。"""
    if baseline_evaluation.routing_snapshot is None:
        raise ValueError("baseline_evaluation必须启用capture_routing_state")
    started = time.perf_counter()
    edges = frozenset(tuple(sorted(map(int, edge))) for edge in baseline_edges)
    state = extract_hop_state(baseline_evaluation)
    feasible = build_feasible_endpoint_index(
        positions, set(edges), dead_satellites
    )
    return HopOptimizationContext(
        edges=edges, state=state, feasible_targets=feasible,
        preparation_seconds=float(time.perf_counter() - started),
    )


def optimize_hop_topology(
    positions: np.ndarray,
    baseline_edges: np.ndarray,
    baseline_evaluation: ResilientEvaluation,
    dead_satellites: frozenset[int],
    *,
    max_clusters: int = 16,
    max_cluster_satellites: int = 32,
    max_rewires: int = 8,
    max_rounds: int = 1,
    max_total_rewires: int | None = None,
    round_move_budgets: tuple[int, ...] | None = None,
    epsilon_round: float | None = None,
    min_remaining_candidates: int = 0,
    minimum_round_gain_fraction: float = 0.0,
    candidate_update: CandidateUpdateMode = "regenerate",
    halo_hops: int = 1,
    sources_per_cluster: int = 8,
    targets_per_source: int = 16,
    cluster_selection: ClusterSelectionMode = "top_hop_work",
    provisional_multiplier: int = 3,
    minimum_marginal_fraction: float = 0.0,
    ownership_mode: OwnershipMode = "none",
    owner_damage_fraction: float = 0.50,
    self_damage_fraction: float = 1.0,
    audit_self_recovery: bool = False,
    context: HopOptimizationContext | None = None,
    candidate_selector: CandidateSelector | None = None,
) -> HopRewiringResult:
    """用一次全局快照完成单轮或多轮局部Residual-HopWork优化。"""
    total_started = time.perf_counter()
    if candidate_update not in ("regenerate", "reuse_initial"):
        raise ValueError(f"未知候选更新模式：{candidate_update}")
    if epsilon_round is not None and not 0.0 <= float(epsilon_round) <= 1.0:
        raise ValueError("epsilon_round必须位于[0, 1]")
    if int(min_remaining_candidates) < 0:
        raise ValueError("min_remaining_candidates不能为负数")
    if round_move_budgets is not None:
        round_budgets = tuple(int(value) for value in round_move_budgets)
        if not round_budgets or any(value <= 0 for value in round_budgets):
            raise ValueError("round_move_budgets必须是非空正整数序列")
    else:
        round_budgets = (max(0, int(max_rewires)),) * max(1, int(max_rounds))
    if context is None:
        context = prepare_hop_context(
            positions, baseline_edges, baseline_evaluation, dead_satellites
        )
        state_seconds = context.preparation_seconds
    else:
        state_seconds = 0.0
    edges = set(context.edges)
    state = context.state
    feasible = context.feasible_targets

    started = time.perf_counter()
    cluster_selection_result = select_hop_clusters(
        state, feasible,
        max_clusters=max_clusters,
        max_satellites=max_cluster_satellites,
        selection_mode=cluster_selection,
        provisional_multiplier=provisional_multiplier,
        minimum_marginal_fraction=minimum_marginal_fraction,
    )
    clusters = list(cluster_selection_result.clusters)
    problems: dict[int, LocalHopProblem] = {
        cluster.id: build_local_hop_problem(
            cluster, state, edges, halo_hops=halo_hops
        ) for cluster in clusters
    }

    def build_evaluators(current_edges: set[Edge]) -> dict[int, LocalHopEvaluator]:
        return {
            cluster_id: LocalHopEvaluator(
                refresh_local_hop_problem(problem, current_edges), state
            )
            for cluster_id, problem in problems.items()
        }

    ownership = (
        assign_core_ownership(clusters, state, dead_satellites)
        if ownership_mode != "none" else None
    )
    current = set(edges)
    protected_edges: set[Edge] = set()
    selected: list[SelectedHopMove] = []
    active_candidates: list[HopCandidate] = []
    round_diagnostics: list[dict] = []
    ownership_diagnostics = None
    generation_seconds = evaluation_seconds = 0.0
    scheduled_total = sum(round_budgets)
    total_limit = min(
        scheduled_total,
        max(0, int(max_total_rewires))
        if max_total_rewires is not None else scheduled_total,
    )
    previous_candidate_keys: set[tuple[frozenset[Edge], frozenset[Edge]]] = set()
    initial_candidates: list[HopCandidate] = []
    initial_scores: dict[CandidateKey, float] = {}
    initial_residual = None
    first_round_gain = None
    first_round_efficiency = None
    cumulative_round_seconds = 0.0
    final_stop_reason = "round_budget_exhausted"

    for round_index, scheduled_round_limit in enumerate(round_budgets, start=1):
        if len(selected) >= total_limit:
            break
        round_started = time.perf_counter()
        evaluators = build_evaluators(current)
        residual_before = float(sum(row.baseline_work for row in evaluators.values()))
        if initial_residual is None:
            initial_residual = max(residual_before, 1e-12)
        current_tables = (
            None if round_index == 1 else {
                cluster_id: evaluator.baseline_tables
                for cluster_id, evaluator in evaluators.items()
            }
        )
        keep_values = compute_hop_keep_values(
            current, state, protected_edges=frozenset(protected_edges)
        )
        self_recovery = None
        if (
            round_index == 1
            and ownership_mode == "core_context_self"
            and audit_self_recovery
        ):
            unrestricted = generate_hop_candidates(
                clusters, state, feasible, current, dead_satellites,
                sources_per_cluster=sources_per_cluster,
                targets_per_source=targets_per_source,
                keep_values=keep_values,
                remaining_hops_by_cluster=current_tables,
            )
            self_recovery = approve_owned_candidates(
                unrestricted, ownership, evaluators,
                owner_damage_fraction=owner_damage_fraction,
                allow_self_ownership=True,
                self_damage_fraction=self_damage_fraction,
                keep_values=keep_values,
            ).diagnostics["self_ownership"]

        refresh_reasons: dict[CandidateKey, str] = {}
        if round_index > 1 and candidate_update == "reuse_initial":
            candidates = []
            for old_candidate in initial_candidates:
                refreshed, reason = refresh_hop_candidate(
                    old_candidate, state, current, dead_satellites,
                    keep_values, current_tables or {},
                )
                key = candidate_action_key(old_candidate)
                refresh_reasons[key] = reason
                if refreshed is not None:
                    candidates.append(refreshed)
            candidates.sort(
                key=lambda row: (
                    -row.net_analytic_saving, row.source, row.target
                )
            )
        else:
            candidates = generate_hop_candidates(
                clusters, state, feasible, current, dead_satellites,
                sources_per_cluster=sources_per_cluster,
                targets_per_source=targets_per_source,
                source_owner_by_node=(
                    ownership.owner_by_satellite
                    if ownership_mode == "core_context_self" else None
                ),
                keep_values=keep_values,
                remaining_hops_by_cluster=current_tables,
            )
            if round_index > 1:
                for old_candidate in initial_candidates:
                    _refreshed, reason = refresh_hop_candidate(
                        old_candidate, state, current, dead_satellites,
                        keep_values, current_tables or {},
                    )
                    refresh_reasons[candidate_action_key(old_candidate)] = reason
        if round_index == 1:
            initial_candidates = list(candidates)
        candidate_keys = {
            (candidate.move.additions, candidate.move.removals)
            for candidate in candidates
        }
        new_opportunities = len(candidate_keys - previous_candidate_keys)
        invalidated = len(previous_candidate_keys - candidate_keys)
        previous_candidate_keys = candidate_keys
        consent_diagnostics = {}

        if ownership_mode in ("core_context", "core_context_self"):
            decision = approve_owned_candidates(
                candidates, ownership, evaluators,
                owner_damage_fraction=owner_damage_fraction,
                allow_self_ownership=ownership_mode == "core_context_self",
                self_damage_fraction=self_damage_fraction,
                keep_values=keep_values,
            )
            scored = [
                (score.net_hop_work_saving, candidate, score)
                for candidate, score in decision.approved
            ]
            active_candidates.extend(
                candidate for candidate, _score in decision.approved
            )
            ownership_diagnostics = {
                "mode": ownership_mode,
                "assignment": ownership.diagnostics,
                "candidate_consent": decision.diagnostics,
            }
            consent_diagnostics = decision.diagnostics
            if self_recovery is not None:
                ownership_diagnostics["unrestricted_self_recovery_audit"] = self_recovery
        elif ownership_mode == "none":
            scored = []
            for candidate in candidates:
                evaluator = evaluators.get(candidate.move.cluster_id)
                if evaluator is None:
                    continue
                score = evaluator.score(candidate)
                if score.net_hop_work_saving > 1e-12:
                    scored.append((score.net_hop_work_saving, candidate, score))
        else:
            raise ValueError(f"未知所有权模式：{ownership_mode}")

        local_scores_for_diagnostics = {
            candidate_action_key(candidate): float(gain)
            for gain, candidate, _score in scored
        }

        # 离线 Oracle 实验只替换候选评价器。默认路径完全不建立 Pool B，
        # 因而不会增加正式 LHR 的计算或改变历史结果。
        if candidate_selector is not None:
            if ownership_mode in ("core_context", "core_context_self"):
                replacement_decision = approve_owned_candidates(
                    candidates, ownership, evaluators,
                    owner_damage_fraction=owner_damage_fraction,
                    allow_self_ownership=ownership_mode == "core_context_self",
                    self_damage_fraction=self_damage_fraction,
                    keep_values=keep_values,
                    require_positive_proposer=False,
                )
                replacement = [
                    (score.net_hop_work_saving, candidate, score)
                    for candidate, score in replacement_decision.approved
                ]
            else:
                replacement = []
                for candidate in candidates:
                    evaluator = evaluators.get(candidate.move.cluster_id)
                    if evaluator is None:
                        continue
                    score = evaluator.score(candidate)
                    replacement.append((
                        score.net_hop_work_saving, candidate, score
                    ))
            scored = candidate_selector(HopCandidateSelectionContext(
                round_index=round_index,
                round_start_edges=frozenset(current),
                local_positive=tuple(scored),
                evaluator_replacement=tuple(replacement),
            ))
        current_scores = {
            candidate_action_key(candidate): local_scores_for_diagnostics.get(
                candidate_action_key(candidate), float(score.net_hop_work_saving)
            )
            for _gain, candidate, score in scored
        }
        if round_index == 1:
            initial_scores = dict(current_scores)
        generation_seconds += time.perf_counter() - round_started

        arbitration_started = time.perf_counter()
        scored.sort(key=lambda row: (-row[0], -row[1].net_analytic_saving))
        before_edges = set(current)
        protected_before = set(protected_edges)
        before_selected = len(selected)
        round_limit = min(
            scheduled_round_limit, total_limit - len(selected)
        )
        for _gain, candidate, score in scored:
            if len(selected) - before_selected >= round_limit:
                break
            proposal = apply_moves(current, (candidate.move,), dead_satellites)
            if proposal is None:
                continue
            current = proposal
            selected.append(SelectedHopMove(candidate, score, round_index))

        round_selected = selected[before_selected:]
        post_evaluators = build_evaluators(current)
        residual_after = float(sum(row.baseline_work for row in post_evaluators.values()))
        residual_gain = residual_before - residual_after
        # 局部批次整体没有正收益时回滚；不调用全局路由。
        if round_selected and residual_gain <= 1e-12:
            current = before_edges
            del selected[before_selected:]
            round_selected = []
            residual_after = residual_before
            residual_gain = 0.0
            post_evaluators = evaluators
        else:
            for row in round_selected:
                protected_edges.update(row.candidate.move.additions)
        evaluation_seconds += time.perf_counter() - arbitration_started

        round_efficiency = (
            residual_gain / len(round_selected) if round_selected else 0.0
        )
        if first_round_gain is None:
            first_round_gain = max(residual_gain, 1e-12)
            first_round_efficiency = max(round_efficiency, 1e-12)

        # 用更新后的局部图再次刷新固定候选池，仅用于诊断候选是否枯竭。
        post_tables = {
            cluster_id: evaluator.baseline_tables
            for cluster_id, evaluator in post_evaluators.items()
        }
        post_keep_values = compute_hop_keep_values(
            current, state, protected_edges=frozenset(protected_edges)
        )
        remaining_candidates: list[HopCandidate] = []
        remaining_refresh_reasons: dict[str, int] = {}
        for old_candidate in initial_candidates:
            refreshed, reason = refresh_hop_candidate(
                old_candidate, state, current, dead_satellites,
                post_keep_values, post_tables,
            )
            remaining_refresh_reasons[reason] = (
                remaining_refresh_reasons.get(reason, 0) + 1
            )
            if refreshed is not None:
                remaining_candidates.append(refreshed)
        if ownership_mode in ("core_context", "core_context_self"):
            remaining_decision = approve_owned_candidates(
                remaining_candidates, ownership, post_evaluators,
                owner_damage_fraction=owner_damage_fraction,
                allow_self_ownership=ownership_mode == "core_context_self",
                self_damage_fraction=self_damage_fraction,
                keep_values=post_keep_values,
            )
            remaining_gains = [
                float(score.net_hop_work_saving)
                for _candidate, score in remaining_decision.approved
                if score.net_hop_work_saving > 1e-12
            ]
        else:
            remaining_gains = []
            for candidate in remaining_candidates:
                evaluator = post_evaluators.get(candidate.move.cluster_id)
                if evaluator is None:
                    continue
                score = evaluator.score(candidate)
                if score.net_hop_work_saving > 1e-12:
                    remaining_gains.append(float(score.net_hop_work_saving))

        transition = None
        if round_index > 1:
            transition = classify_round_transition(
                initial_candidates=initial_candidates,
                current_candidates=candidates,
                initial_edges=set(edges),
                current_edges=before_edges,
                dead_satellites=dead_satellites,
                protected_edges=protected_before,
                initial_scores=initial_scores,
                current_scores=current_scores,
                accepted=[row.candidate for row in round_selected],
                refresh_reasons=refresh_reasons,
            )

        degree_before: dict[int, int] = {}
        degree_after: dict[int, int] = {}
        for edge in before_edges:
            for node in edge:
                degree_before[node] = degree_before.get(node, 0) + 1
        for edge in current:
            for node in edge:
                degree_after[node] = degree_after.get(node, 0) + 1
        traffic_change = {"improved": 0.0, "unchanged": 0.0, "worsened": 0.0}
        for cluster_id, evaluator in evaluators.items():
            after = post_evaluators[cluster_id]
            for commodity in evaluator.problem.commodities:
                before_hops = evaluator.baseline_tables[
                    commodity.destination_group
                ].get(commodity.source, float("inf"))
                after_hops = after.baseline_tables[
                    commodity.destination_group
                ].get(commodity.source, float("inf"))
                if after_hops < before_hops - 1e-12:
                    key = "improved"
                elif after_hops > before_hops + 1e-12:
                    key = "worsened"
                else:
                    key = "unchanged"
                traffic_change[key] += float(commodity.traffic_mbps)
        classified_traffic = max(sum(traffic_change.values()), 1e-12)
        destination_groups = sorted({
            int(group)
            for row in round_selected
            for group in row.candidate.destination_groups
        })
        round_seconds = float(time.perf_counter() - round_started)
        cumulative_round_seconds += round_seconds
        gain_ratio = residual_gain / first_round_gain
        stop_reason = None
        if not round_selected:
            stop_reason = "no_accepted_move"
        elif len(selected) >= total_limit:
            stop_reason = "total_move_budget_reached"
        elif round_index >= len(round_budgets):
            stop_reason = "round_budget_exhausted"
        elif epsilon_round is not None and gain_ratio < float(epsilon_round):
            stop_reason = "round_gain_below_threshold"
        elif len(remaining_gains) < int(min_remaining_candidates):
            stop_reason = "candidate_pool_below_threshold"
        elif residual_gain / max(initial_residual, 1e-12) < max(
            float(minimum_round_gain_fraction), 0.0
        ):
            stop_reason = "legacy_gain_below_threshold"

        round_diagnostics.append({
            "round_index": round_index,
            "candidate_update": candidate_update,
            "candidate_pool_fingerprint": action_fingerprint(candidates),
            "selected_move_fingerprint": selected_fingerprint([
                row.candidate for row in round_selected
            ]),
            "generated_candidates": len(candidates),
            "ownership_valid_candidates": len(scored),
            "valid_candidates_before_round": len(scored),
            "remaining_valid_candidates": len(remaining_gains),
            "accepted_moves": len(round_selected),
            "scheduled_move_budget": scheduled_round_limit,
            "residual_hop_work_before": residual_before,
            "residual_hop_work_reduction": residual_gain,
            "residual_hop_work_after": residual_after,
            "residual_fraction": residual_after / max(initial_residual, 1e-12),
            "round_gain_fraction_of_first": gain_ratio,
            "hop_work_reduction_per_move": round_efficiency,
            "round_efficiency_fraction_of_first": (
                round_efficiency / first_round_efficiency
            ),
            "best_candidate_gain_before_round": (
                max(current_scores.values()) if current_scores else 0.0
            ),
            "median_candidate_gain_before_round": (
                float(np.median(tuple(current_scores.values())))
                if current_scores else 0.0
            ),
            "best_remaining_candidate_gain": (
                max(remaining_gains) if remaining_gains else 0.0
            ),
            "median_remaining_candidate_gain": (
                float(np.median(remaining_gains)) if remaining_gains else 0.0
            ),
            "remaining_candidate_refresh_reasons": remaining_refresh_reasons,
            "round_seconds": round_seconds,
            "cumulative_round_seconds": cumulative_round_seconds,
            "stop_after_round": stop_reason is not None,
            "stop_reason": stop_reason,
            "selected_affected_traffic_mbps_sum": float(sum(
                row.candidate.affected_traffic_mbps for row in round_selected
            )),
            "selected_destination_groups": destination_groups,
            "traffic_fraction_improved": traffic_change["improved"] / classified_traffic,
            "traffic_fraction_unchanged": traffic_change["unchanged"] / classified_traffic,
            "traffic_fraction_worsened": traffic_change["worsened"] / classified_traffic,
            "cross_core_proposals": int(
                consent_diagnostics.get("cross_core_proposal_count", 0)
            ),
            "core_to_self_proposals": int(
                consent_diagnostics.get("candidate_classes", {}).get("core_to_self", 0)
            ),
            "new_candidate_opportunities": new_opportunities,
            "invalidated_previous_candidates": invalidated,
            "ports_freed": sum(
                max(degree_before.get(node, 0) - degree_after.get(node, 0), 0)
                for node in degree_before | degree_after
            ),
            "ports_consumed": sum(
                max(degree_after.get(node, 0) - degree_before.get(node, 0), 0)
                for node in degree_before | degree_after
            ),
            "protected_episode_edges": len(protected_edges),
            "transition_from_round1": transition,
        })
        if stop_reason is not None:
            final_stop_reason = stop_reason
            break

    diagnostics = build_hop_diagnostics(
        clusters,
        active_candidates,
        cluster_selection_result.diagnostics,
        [row.candidate.move.cluster_id for row in selected],
    )
    if ownership_diagnostics is not None:
        diagnostics["ownership"] = ownership_diagnostics
    diagnostics["multi_round"] = {
        "requested_rounds": len(round_budgets),
        "completed_rounds": len(round_diagnostics),
        "candidate_update": candidate_update,
        "round_move_budgets": list(round_budgets),
        "total_move_limit": total_limit,
        "epsilon_round": epsilon_round,
        "min_remaining_candidates": int(min_remaining_candidates),
        "stop_reason": final_stop_reason,
        "new_edges_protected_within_episode": True,
        "rounds": round_diagnostics,
    }
    timings = {
        "state_and_feasibility": float(state_seconds),
        "cluster_and_candidate_generation": float(generation_seconds),
        "local_evaluation_and_arbitration": float(evaluation_seconds),
        "total_optimization": float(time.perf_counter() - total_started),
    }
    return HopRewiringResult(
        edges=np.asarray(sorted(current), dtype=np.int16),
        state=state,
        clusters=tuple(clusters),
        candidates=tuple(active_candidates),
        selected=tuple(selected),
        diagnostics=diagnostics,
        timings=timings,
    )


def optimize_adaptive_hop_topology(
    positions: np.ndarray,
    baseline_edges: np.ndarray,
    baseline_evaluation: ResilientEvaluation,
    dead_satellites: frozenset[int],
    **kwargs,
) -> HopRewiringResult:
    """运行验证后冻结的Adaptive Residual HopWork Rewiring。"""
    kwargs.setdefault("max_clusters", 16)
    kwargs.setdefault("max_cluster_satellites", 16)
    kwargs.setdefault("round_move_budgets", ADAPTIVE_ROUND_BUDGETS)
    kwargs.setdefault("epsilon_round", ADAPTIVE_EPSILON_ROUND)
    kwargs.setdefault(
        "min_remaining_candidates", ADAPTIVE_MIN_REMAINING_CANDIDATES
    )
    kwargs.setdefault("candidate_update", "reuse_initial")
    kwargs.setdefault("cluster_selection", "marginal_coverage")
    kwargs.setdefault("ownership_mode", "core_context_self")
    return optimize_hop_topology(
        positions, baseline_edges, baseline_evaluation, dead_satellites, **kwargs
    )
