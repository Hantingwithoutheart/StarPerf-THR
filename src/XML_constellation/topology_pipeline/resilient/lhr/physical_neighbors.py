"""为一个时隙预计算物理可行的动态ISL端点。"""

from __future__ import annotations

import numpy as np

from src.XML_constellation.constellation_traffic.ground_demand.pipeline_config import (
    MAX_ISL_DIST_KM,
    N_ORBITS,
    N_SATS,
    N_SATS_PER_ORBIT,
)
from src.XML_constellation.constellation_traffic.ground_demand.traffic_clusters import (
    satellite_distance_km,
)


def build_feasible_endpoint_index(
    positions: np.ndarray,
    current_edges: set[tuple[int, int]],
    dead_satellites: frozenset[int],
    *,
    max_orbit_delta: int = 9,
    max_phase_delta: int = 8,
) -> dict[int, tuple[int, ...]]:
    """利用Orbit-Phase窗口避免为每个源节点扫描完整星座。"""
    existing = {tuple(sorted(map(int, edge))) for edge in current_edges}
    result: dict[int, tuple[int, ...]] = {}
    for source in range(1, N_SATS + 1):
        if source in dead_satellites:
            result[source] = ()
            continue
        orbit, phase = divmod(source - 1, N_SATS_PER_ORBIT)
        targets: set[int] = set()
        for orbit_step in range(-int(max_orbit_delta), int(max_orbit_delta) + 1):
            if orbit_step == 0:
                continue
            target_orbit = (orbit + orbit_step) % N_ORBITS
            for phase_step in range(-int(max_phase_delta), int(max_phase_delta) + 1):
                target_phase = (phase + phase_step) % N_SATS_PER_ORBIT
                target = target_orbit * N_SATS_PER_ORBIT + target_phase + 1
                edge = tuple(sorted((source, target)))
                if target in dead_satellites or edge in existing:
                    continue
                if satellite_distance_km(positions, source, target) <= MAX_ISL_DIST_KM:
                    targets.add(target)
        result[source] = tuple(sorted(targets))
    return result
