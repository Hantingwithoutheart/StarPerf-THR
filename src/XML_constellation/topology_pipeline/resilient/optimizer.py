from dataclasses import dataclass
import numpy as np
from src.XML_constellation.constellation_traffic.ground_demand.pipeline_config import N_SATS

@dataclass(frozen=True)
class RepairMove:
    """一次可独立应用的拓扑修改。"""

    additions: frozenset[tuple[int, int]]
    removals: frozenset[tuple[int, int]]
    proxy_gain: float
    kind: str
    cluster_id: int


def apply_moves(
    current_edges: set[tuple[int, int]],
    moves: tuple[RepairMove, ...],
    dead_satellites: frozenset[int],
) -> set[tuple[int, int]] | None:
    """联合应用move并统一验证边冲突、失效端点和四端口约束。"""
    additions: set[tuple[int, int]] = set()
    removals: set[tuple[int, int]] = set()
    for move in moves:
        if (
            additions & (move.additions | move.removals)
            or removals & (move.additions | move.removals)
        ):
            return None
        additions.update(move.additions)
        removals.update(move.removals)
    if not removals <= current_edges or additions & (current_edges - removals):
        return None
    if any(node in dead_satellites for edge in additions for node in edge):
        return None
    proposal = (current_edges - removals) | additions
    degree = np.zeros(N_SATS + 1, dtype=np.int8)
    for first, second in proposal:
        degree[first] += 1
        degree[second] += 1
    if int(degree.max(initial=0)) > 4:
        return None
    return proposal
