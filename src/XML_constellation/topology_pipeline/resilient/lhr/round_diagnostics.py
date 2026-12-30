"""LHR 多轮优化的候选来源、失效原因与可复现指纹。"""

from __future__ import annotations

from collections import Counter
import hashlib
import json

from src.XML_constellation.topology_pipeline.resilient.optimizer import apply_moves
from src.XML_constellation.topology_pipeline.resilient.lhr.candidates import (
    CandidateKey,
    HopCandidate,
    candidate_action_key,
)


Edge = tuple[int, int]


def _serial_key(key: CandidateKey) -> list[list[list[int]]]:
    return [
        [list(edge) for edge in sorted(key[0])],
        [list(edge) for edge in sorted(key[1])],
    ]


def action_fingerprint(candidates: list[HopCandidate] | tuple[HopCandidate, ...]) -> str:
    """对候选动作集合生成与顺序、分数和提出者无关的稳定指纹。"""
    rows = sorted(
        (_serial_key(candidate_action_key(row)) for row in candidates),
        key=lambda row: json.dumps(row, separators=(",", ":")),
    )
    payload = json.dumps(rows, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def selected_fingerprint(candidates: list[HopCandidate] | tuple[HopCandidate, ...]) -> str:
    """对有序已选动作生成稳定指纹，用于核验三种方法的第一轮一致性。"""
    rows = [_serial_key(candidate_action_key(row)) for row in candidates]
    payload = json.dumps(rows, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def _degree(edges: set[Edge]) -> dict[int, int]:
    result: dict[int, int] = {}
    for edge in edges:
        for node in edge:
            result[node] = result.get(node, 0) + 1
    return result


def classify_round_transition(
    initial_candidates: list[HopCandidate],
    current_candidates: list[HopCandidate],
    initial_edges: set[Edge],
    current_edges: set[Edge],
    dead_satellites: frozenset[int],
    protected_edges: set[Edge],
    initial_scores: dict[CandidateKey, float],
    current_scores: dict[CandidateKey, float],
    accepted: list[HopCandidate],
    refresh_reasons: dict[CandidateKey, str] | None = None,
) -> dict:
    """用可复现规则解释Round 2候选来源和Round 1候选失效原因。"""
    old = {candidate_action_key(row): row for row in initial_candidates}
    new = {candidate_action_key(row): row for row in current_candidates}
    old_rank = {
        key: index for index, (key, _score) in enumerate(sorted(
            initial_scores.items(), key=lambda row: (-row[1], _serial_key(row[0]))
        ))
    }
    new_rank = {
        key: index for index, (key, _score) in enumerate(sorted(
            current_scores.items(), key=lambda row: (-row[1], _serial_key(row[0]))
        ))
    }
    classes: dict[CandidateKey, str] = {}
    rank_threshold = max(3, len(old_rank) // 10)
    for key, candidate in new.items():
        if key not in old:
            classes[key] = (
                "newly_feasible"
                if apply_moves(initial_edges, (candidate.move,), dead_satellites) is None
                else "newly_valuable"
            )
            continue
        old_score = initial_scores.get(key, old[key].net_analytic_saving)
        new_score = current_scores.get(key, candidate.net_analytic_saving)
        relative_change = abs(new_score - old_score) / max(abs(old_score), 1e-12)
        rank_gain = old_rank.get(key, len(old_rank)) - new_rank.get(key, len(new_rank))
        classes[key] = (
            "residual_re_ranking"
            if rank_gain >= rank_threshold and relative_change <= 0.15
            else "persistent"
        )

    invalid = Counter()
    degrees = _degree(current_edges)
    reasons = refresh_reasons or {}
    for key, candidate in old.items():
        if key in new:
            continue
        additions, removals = key
        if any(edge in current_edges for edge in additions):
            reason = "shortcut_already_present"
        elif any(edge not in current_edges for edge in removals):
            reason = "removed_edge_missing"
        elif any(edge in protected_edges for edge in removals):
            reason = "protected_episode_edge"
        elif apply_moves(current_edges, (candidate.move,), dead_satellites) is None:
            removed_degree = Counter(node for edge in removals for node in edge)
            consumed = any(
                degrees.get(node, 0) - removed_degree.get(node, 0) >= 4
                for edge in additions for node in edge
            )
            reason = "endpoint_port_consumed" if consumed else "topology_legality_changed"
        else:
            reason = reasons.get(key, "superseded_or_topk_pruned")
        invalid[reason] += 1

    accepted_classes = Counter(
        classes.get(candidate_action_key(row), "unclassified") for row in accepted
    )
    return {
        "round2_candidate_classes": dict(Counter(classes.values())),
        "accepted_round2_classes": dict(accepted_classes),
        "invalidated_round1_reasons": dict(invalid),
        "classification_by_action": {
            json.dumps(_serial_key(key), separators=(",", ":")): value
            for key, value in classes.items()
        },
    }
