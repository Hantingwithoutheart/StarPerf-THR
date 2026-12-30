"""LHR Cluster、流量语义与候选冗余诊断。"""

from __future__ import annotations

import numpy as np

from src.XML_constellation.topology_pipeline.resilient.lhr.candidates import (
    HopCandidate,
)
from src.XML_constellation.topology_pipeline.resilient.lhr.clusters import (
    HopCluster,
)
from src.XML_constellation.topology_pipeline.resilient.lhr.coverage import (
    profile_cosine,
    weighted_overlap,
)


def _distribution(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=float)
    if not array.size:
        return {"mean": 0.0, "p50": 0.0, "p95": 0.0, "max": 0.0}
    return {
        "mean": float(array.mean()),
        "p50": float(np.quantile(array, 0.50)),
        "p95": float(np.quantile(array, 0.95)),
        "max": float(array.max()),
    }


def _candidate_id(candidate: HopCandidate) -> tuple:
    return (
        tuple(sorted(candidate.move.additions)),
        tuple(sorted(candidate.move.removals)),
    )


def build_hop_diagnostics(
    clusters: tuple[HopCluster, ...] | list[HopCluster],
    candidates: tuple[HopCandidate, ...] | list[HopCandidate],
    selection: dict,
    selected_cluster_ids: list[int] | None = None,
) -> dict:
    """分别报告节点、目的、路径和候选重叠，避免一个不透明总分。"""
    clusters = list(clusters)
    candidate_sets = {cluster.id: set() for cluster in clusters}
    for candidate in candidates:
        support = candidate.supporting_clusters or (candidate.move.cluster_id,)
        identity = _candidate_id(candidate)
        for cluster_id in support:
            candidate_sets.setdefault(int(cluster_id), set()).add(identity)

    node_overlap: list[float] = []
    destination_overlap: list[float] = []
    path_overlap: list[float] = []
    candidate_overlap: list[float] = []
    for index, first in enumerate(clusters):
        a_nodes = set(first.members)
        a_profile = first.coverage.destination_profile()
        for second in clusters[index + 1 :]:
            b_nodes = set(second.members)
            union = a_nodes | b_nodes
            node_overlap.append(len(a_nodes & b_nodes) / len(union) if union else 0.0)
            destination_overlap.append(profile_cosine(
                a_profile, second.coverage.destination_profile()
            ))
            path_overlap.append(weighted_overlap(first.coverage, second.coverage))
            a_candidates = candidate_sets.get(first.id, set())
            b_candidates = candidate_sets.get(second.id, set())
            candidate_union = a_candidates | b_candidates
            candidate_overlap.append(
                len(a_candidates & b_candidates) / len(candidate_union)
                if candidate_union else 0.0
            )

    exact_duplicates = sum(
        max(len(candidate.supporting_clusters), 1) - 1 for candidate in candidates
    )
    move_counts: dict[int, int] = {}
    for cluster_id in selected_cluster_ids or []:
        move_counts[int(cluster_id)] = move_counts.get(int(cluster_id), 0) + 1
    return {
        "cluster_selection": selection,
        "pairwise_similarity": {
            "node_jaccard": _distribution(node_overlap),
            "destination_cosine": _distribution(destination_overlap),
            "path_hopwork_overlap": _distribution(path_overlap),
            "candidate_jaccard": _distribution(candidate_overlap),
        },
        "candidate_redundancy": {
            "raw_candidate_count": len(candidates) + int(exact_duplicates),
            "unique_candidate_count": len(candidates),
            "exact_duplicate_count": int(exact_duplicates),
            "multi_cluster_supported_count": sum(
                len(candidate.supporting_clusters) > 1 for candidate in candidates
            ),
        },
        "final_move_distribution": {
            "selected_move_count": len(selected_cluster_ids or []),
            "contributing_cluster_count": len(move_counts),
            "moves_per_cluster": {
                str(cluster_id): count for cluster_id, count in sorted(move_counts.items())
            },
        },
    }
