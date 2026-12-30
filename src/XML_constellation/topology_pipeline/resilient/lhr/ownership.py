"""LHR 的 Core–Context 临时所有权与跨 Core 同意。

Context 可以被多个 Cluster 读取；真正能够修改端口的 Core owner 每轮唯一。
本模块只使用冻结的基线路由摘要和 Cluster 局部评价器，不触发全局重路由。
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal

import numpy as np

from src.XML_constellation.constellation_traffic.ground_demand.pipeline_config import N_SATS
from src.XML_constellation.topology_pipeline.resilient.lhr.candidates import (
    HopCandidate,
    HopKeepValue,
)
from src.XML_constellation.topology_pipeline.resilient.lhr.clusters import HopCluster
from src.XML_constellation.topology_pipeline.resilient.lhr.state import HopState
from src.XML_constellation.topology_pipeline.resilient.lhr.local_evaluator import (
    LocalHopEvaluator,
    LocalHopScore,
)


OwnershipClass = Literal[
    "intra_core", "cross_core", "core_to_self", "self_only",
    "owner_to_unowned", "third_party",
]


@dataclass(frozen=True)
class CoreOwnership:
    """一个优化轮次内的临时写权限。"""

    owner_by_satellite: dict[int, int]
    claims_by_satellite: dict[int, tuple[int, ...]]
    core_by_cluster: dict[int, tuple[int, ...]]
    context_by_cluster: dict[int, tuple[int, ...]]
    self_owned_satellites: frozenset[int]
    unavailable_satellites: frozenset[int]
    diagnostics: dict


@dataclass(frozen=True)
class CandidateConsent:
    owner_cluster: int | None
    accepted: bool
    reason: str
    local_hop_work_change: float
    owner_kind: str = "cluster"
    satellite: int | None = None


@dataclass(frozen=True)
class OwnershipCandidateResult:
    approved: tuple[tuple[HopCandidate, LocalHopScore], ...]
    diagnostics: dict


def _node_responsibility(cluster: HopCluster, state: HopState, node: int) -> float:
    """估计 Cluster 对某颗活跃卫星承担的 HopWork 责任。"""
    groups = tuple(cluster.coverage.destination_profile()) or state.important_groups(cluster.seed)
    value = 0.0
    for group in groups:
        traffic = float(state.destination_traffic[node, group])
        hops = float(state.remaining_hops[node, group])
        if traffic > 0.0 and np.isfinite(hops):
            value += traffic * hops
    return value


def assign_core_ownership(
    clusters: list[HopCluster] | tuple[HopCluster, ...],
    state: HopState,
    dead_satellites: frozenset[int] = frozenset(),
) -> CoreOwnership:
    """为可主动发起改线的节点分配唯一临时 owner。

    seed、路径节点和共享意图节点会产生写权限申请；shortcut 节点只作为
    Context。所有权按节点相关 HopWork、Cluster 边际责任和确定性规则分配。
    """
    clusters = list(clusters)
    claims: dict[int, list[tuple[float, float, int, int]]] = {}
    for cluster in clusters:
        active = {
            int(cluster.seed),
            *map(int, cluster.traffic_path_nodes),
            *map(int, cluster.shared_intent_nodes),
        }
        for node in active:
            responsibility = _node_responsibility(cluster, state, node)
            if responsibility <= 0.0:
                continue
            claims.setdefault(node, []).append((
                responsibility,
                float(cluster.marginal_covered_hop_work),
                int(node == cluster.seed),
                int(cluster.id),
            ))

    owner_by_satellite: dict[int, int] = {}
    claims_by_satellite: dict[int, tuple[int, ...]] = {}
    for node, rows in claims.items():
        # 最大责任优先；最后用较小 Cluster id 保证完全可复现。
        winner = max(rows, key=lambda row: (row[0], row[1], row[2], -row[3]))
        owner_by_satellite[int(node)] = int(winner[3])
        claims_by_satellite[int(node)] = tuple(sorted(row[3] for row in rows))

    core_by_cluster = {cluster.id: [] for cluster in clusters}
    for node, owner in owner_by_satellite.items():
        core_by_cluster[owner].append(node)
    context_by_cluster = {
        cluster.id: sorted(
            node for node in cluster.members
            if owner_by_satellite.get(int(node)) != cluster.id
        )
        for cluster in clusters
    }
    context_memberships = [node for nodes in context_by_cluster.values() for node in nodes]
    contested = [node for node, owners in claims_by_satellite.items() if len(owners) > 1]
    self_owned = frozenset(
        node for node in range(1, N_SATS + 1)
        if node not in owner_by_satellite and node not in dead_satellites
    )
    diagnostics = {
        "owned_satellite_count": len(owner_by_satellite),
        "cluster_delegated_satellite_count": len(owner_by_satellite),
        "self_owned_satellite_count": len(self_owned),
        "unavailable_satellite_count": len(dead_satellites),
        "claim_count": int(sum(len(value) for value in claims_by_satellite.values())),
        "contested_satellite_count": len(contested),
        "maximum_claims_per_satellite": max(
            (len(value) for value in claims_by_satellite.values()), default=0
        ),
        "core_memberships": len(owner_by_satellite),
        "core_overlap_count": 0,
        "context_memberships": len(context_memberships),
        "context_unique_satellites": len(set(context_memberships)),
        "context_duplicate_memberships": len(context_memberships) - len(set(context_memberships)),
        "core_size_by_cluster": {
            str(cluster_id): len(nodes)
            for cluster_id, nodes in sorted(core_by_cluster.items())
        },
        "context_size_by_cluster": {
            str(cluster_id): len(nodes)
            for cluster_id, nodes in sorted(context_by_cluster.items())
        },
    }
    return CoreOwnership(
        owner_by_satellite=owner_by_satellite,
        claims_by_satellite=claims_by_satellite,
        core_by_cluster={
            cluster_id: tuple(sorted(nodes)) for cluster_id, nodes in core_by_cluster.items()
        },
        context_by_cluster={
            cluster_id: tuple(nodes) for cluster_id, nodes in context_by_cluster.items()
        },
        self_owned_satellites=self_owned,
        unavailable_satellites=frozenset(dead_satellites),
        diagnostics=diagnostics,
    )


def _modified_nodes(candidate: HopCandidate) -> set[int]:
    return {
        int(node)
        for edge in candidate.move.additions | candidate.move.removals
        for node in edge
    }


def _ownership_class(
    candidate: HopCandidate,
    ownership: CoreOwnership,
    allow_self_ownership: bool,
) -> OwnershipClass:
    modified = _modified_nodes(candidate)
    owners = {
        ownership.owner_by_satellite[node]
        for node in modified if node in ownership.owner_by_satellite
    }
    self_nodes = modified & ownership.self_owned_satellites
    if len(owners) > 1:
        return "cross_core"
    if len(owners) == 1:
        if allow_self_ownership and self_nodes:
            return "core_to_self"
        has_unowned = any(node not in ownership.owner_by_satellite for node in modified)
        return "owner_to_unowned" if has_unowned else "intra_core"
    if allow_self_ownership and self_nodes:
        return "self_only"
    return "third_party"


def _with_proposer(candidate: HopCandidate, proposer: int) -> HopCandidate:
    return replace(candidate, move=replace(candidate.move, cluster_id=int(proposer)))


def approve_owned_candidates(
    candidates: list[HopCandidate] | tuple[HopCandidate, ...],
    ownership: CoreOwnership,
    evaluators: dict[int, LocalHopEvaluator],
    *,
    owner_damage_fraction: float = 0.50,
    allow_self_ownership: bool = False,
    self_damage_fraction: float = 1.0,
    keep_values: dict[tuple[int, int], HopKeepValue] | None = None,
    require_positive_proposer: bool = True,
) -> OwnershipCandidateResult:
    """选择合法提议者，并让所有受影响 Core owner 执行本地同意检查。

    非 owner 可以发现候选，但提议者必须拥有至少一个被修改端点。其他 owner
    不必从候选中获益，只需确认自身局部损失没有超过提议收益的容忍比例。
    """
    approved: list[tuple[HopCandidate, LocalHopScore]] = []
    class_counts = {name: 0 for name in (
        "intra_core", "cross_core", "core_to_self", "self_only",
        "owner_to_unowned", "third_party",
    )}
    rejection_reasons: dict[str, int] = {}
    cross_total = cross_accepted = authorized_raw = 0
    best_all = best_rejected = 0.0
    records = []
    former_unowned_total = former_unowned_recovered = 0
    former_unowned_rejections: dict[str, int] = {}

    for candidate in candidates:
        modified = _modified_nodes(candidate)
        owners = tuple(sorted({
            ownership.owner_by_satellite[node]
            for node in modified if node in ownership.owner_by_satellite
        }))
        self_nodes = modified & ownership.self_owned_satellites
        former_unowned = any(
            node in self_nodes for edge in candidate.move.removals for node in edge
        )
        former_unowned_total += int(former_unowned)
        category = _ownership_class(candidate, ownership, allow_self_ownership)
        class_counts[category] += 1
        if category == "cross_core":
            cross_total += 1

        supporters = candidate.supporting_clusters or (candidate.move.cluster_id,)
        eligible = tuple(sorted(
            cluster_id for cluster_id in supporters
            if any(ownership.owner_by_satellite.get(node) == cluster_id for node in modified)
        ))
        authorized_raw += len(eligible)
        best_all = max(best_all, float(candidate.net_analytic_saving))
        reason = "accepted"
        consents: list[CandidateConsent] = []
        proposer_score = None
        proposer = None

        # Cluster 外节点保持基线控制：允许占用空闲端口，但禁止删除其旧边。
        if not allow_self_ownership and any(
            node not in ownership.owner_by_satellite
            for edge in candidate.move.removals for node in edge
        ):
            reason = "unowned_removal"
        elif not eligible:
            reason = "third_party_only"
        else:
            scored_proposers = []
            for cluster_id in eligible:
                evaluator = evaluators.get(cluster_id)
                if evaluator is None:
                    continue
                score = evaluator.score(candidate)
                scored_proposers.append((score.net_hop_work_saving, -cluster_id, score))
            if not scored_proposers:
                reason = "missing_proposer_evaluator"
            else:
                _gain, negative_id, proposer_score = max(
                    scored_proposers, key=lambda row: (row[0], row[1])
                )
                proposer = -negative_id
                if (
                    require_positive_proposer
                    and proposer_score.net_hop_work_saving <= 1e-12
                ):
                    reason = "low_proposer_benefit"

        if reason == "accepted" and proposer is not None and proposer_score is not None:
            # SELF卫星只读取端口和全局基线KeepValue，不运行全局路由。
            for satellite in sorted(self_nodes):
                removed = {
                    edge for edge in candidate.move.removals if satellite in edge
                }
                if not removed:
                    consents.append(CandidateConsent(
                        None, True, "free_port_lease", 0.0,
                        owner_kind="self", satellite=satellite,
                    ))
                    continue
                summaries = [
                    keep_values.get(edge) if keep_values is not None else None
                    for edge in removed
                ]
                if any(value is None for value in summaries):
                    reason = "missing_self_keep_value"
                    consents.append(CandidateConsent(
                        None, False, reason, 0.0,
                        owner_kind="self", satellite=satellite,
                    ))
                    break
                if any(value.fixed or value.bridge for value in summaries if value is not None):
                    reason = "self_protected_edge"
                    consents.append(CandidateConsent(
                        None, False, reason, 0.0,
                        owner_kind="self", satellite=satellite,
                    ))
                    break
                damage = float(sum(value.hop_damage for value in summaries if value is not None))
                allowed = float(self_damage_fraction) * float(
                    candidate.analytic_hop_work_saving
                )
                accepted = damage <= allowed + 1e-12
                reason = "accepted" if accepted else "high_self_keep_value"
                consents.append(CandidateConsent(
                    None, accepted,
                    "acceptable_self_damage" if accepted else reason,
                    -damage, owner_kind="self", satellite=satellite,
                ))
                if not accepted:
                    break

        if reason == "accepted" and proposer is not None and proposer_score is not None:
            total_damage = 0.0
            for owner in owners:
                if owner == proposer:
                    consents.append(CandidateConsent(owner, True, "proposer", 0.0))
                    continue
                evaluator = evaluators.get(owner)
                if evaluator is None:
                    consents.append(CandidateConsent(owner, False, "missing_owner_evaluator", 0.0))
                    reason = "missing_owner_evaluator"
                    break
                owner_score = evaluator.score(candidate)
                damage = max(-float(owner_score.net_hop_work_saving), 0.0)
                # Oracle replacement 池移除 proposer 的局部正收益门时，其他 owner
                # 仍不得承受损失；正式 LHR 的正收益路径保持原公式不变。
                allowed = float(owner_damage_fraction) * max(
                    float(proposer_score.net_hop_work_saving), 0.0
                )
                accepted = damage <= allowed + 1e-12
                consents.append(CandidateConsent(
                    owner, accepted,
                    "acceptable_damage" if accepted else "high_owner_damage",
                    -damage,
                ))
                total_damage += damage
                if not accepted:
                    reason = "high_owner_damage"
                    break
            if (
                require_positive_proposer
                and reason == "accepted"
                and total_damage >= proposer_score.net_hop_work_saving
            ):
                reason = "nonpositive_joint_utility"

        if reason == "accepted" and proposer is not None and proposer_score is not None:
            approved.append((_with_proposer(candidate, proposer), proposer_score))
            former_unowned_recovered += int(former_unowned)
            if category == "cross_core":
                cross_accepted += 1
        else:
            rejection_reasons[reason] = rejection_reasons.get(reason, 0) + 1
            best_rejected = max(best_rejected, float(candidate.net_analytic_saving))
            if former_unowned:
                former_unowned_rejections[reason] = (
                    former_unowned_rejections.get(reason, 0) + 1
                )

        records.append({
            "analytic_hop_work_saving": float(candidate.net_analytic_saving),
            "additions": [list(edge) for edge in sorted(candidate.move.additions)],
            "removals": [list(edge) for edge in sorted(candidate.move.removals)],
            "ownership_class": category,
            "supporting_clusters": list(map(int, supporters)),
            "eligible_proposers": list(map(int, eligible)),
            "required_owners": list(map(int, owners)),
            "required_self_owners": list(map(int, sorted(self_nodes))),
            "selected_proposer": proposer,
            "decision": "ACCEPT" if reason == "accepted" else "REJECT",
            "reason": reason,
            "consents": [consent.__dict__ for consent in consents],
        })

    raw = sum(max(len(candidate.supporting_clusters), 1) for candidate in candidates)
    diagnostics = {
        "candidate_classes": class_counts,
        "canonical_candidate_count": len(candidates),
        "raw_candidate_count": int(raw),
        "authorized_raw_proposal_count": int(authorized_raw),
        "approved_candidate_count": len(approved),
        "rejected_candidate_count": len(candidates) - len(approved),
        "rejection_reasons": rejection_reasons,
        "cross_core_proposal_count": int(cross_total),
        "cross_core_accepted_count": int(cross_accepted),
        "cross_core_consent_rate": float(cross_accepted / cross_total) if cross_total else 0.0,
        "self_ownership": {
            "former_unowned_removal_count": int(former_unowned_total),
            "recovered_candidate_count": int(former_unowned_recovered),
            "still_rejected_count": int(former_unowned_total - former_unowned_recovered),
            "rejection_reasons": former_unowned_rejections,
        },
        "ownership_opportunity_loss": {
            "best_unconstrained_analytic_saving": float(best_all),
            "best_rejected_analytic_saving": float(best_rejected),
            "best_rejected_to_best_ratio": float(best_rejected / best_all) if best_all > 0.0 else 0.0,
        },
        # 完整结果已由聚合计数表达；仅保留最高分样本，避免正式JSON膨胀。
        "candidate_record_samples": records[:32],
    }
    return OwnershipCandidateResult(tuple(approved), diagnostics)
