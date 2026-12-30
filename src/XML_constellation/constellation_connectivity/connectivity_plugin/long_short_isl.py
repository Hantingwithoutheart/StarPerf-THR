from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import h5py
import numpy as np
from tqdm import tqdm

from src.XML_constellation.constellation_traffic.ground_demand.pipeline_config import (
    CLUSTER_ROOT,
    MAX_ISL_DIST_KM,
    N_ORBITS,
    N_SATS,
    N_SATS_PER_ORBIT,
)
from src.XML_constellation.constellation_traffic.ground_demand.traffic_clusters import (
    satellite_distance_km,
)


LSL_MAX_ORBIT_SEPARATION = 9


def _satellite(orbit: int, phase: int) -> int:
    return int(orbit) * N_SATS_PER_ORBIT + int(phase) + 1


def _orbit_phase(satellite: int) -> tuple[int, int]:
    return divmod(int(satellite) - 1, N_SATS_PER_ORBIT)


def _intra_orbit_edges() -> list[tuple[int, int]]:
    return [
        (_satellite(orbit, phase), _satellite(orbit, (phase + 1) % N_SATS_PER_ORBIT))
        for orbit in range(N_ORBITS)
        for phase in range(N_SATS_PER_ORBIT)
    ]


def _separation_cycle(orbit: int, maximum: int) -> list[int]:
    values = list(range(1, int(maximum) + 1))
    return list(reversed(values)) if int(orbit) % 2 == 0 else values


def _nearest_candidate(
    source: int,
    candidates: Iterable[int],
    positions: np.ndarray,
    degree: dict[int, int] | None,
    selected: set[tuple[int, int]],
) -> int | None:
    feasible = []
    for target in candidates:
        edge = tuple(sorted((int(source), int(target))))
        if (
            source == target
            or (degree is not None and degree[target] >= 4)
            or edge in selected
        ):
            continue
        distance = satellite_distance_km(positions, source, target)
        if distance <= MAX_ISL_DIST_KM + 1e-9:
            feasible.append((distance, int(target)))
    return min(feasible)[1] if feasible else None


def global_lsl_links(
    positions: np.ndarray,
    maximum_separation: int = LSL_MAX_ORBIT_SEPARATION,
) -> list[tuple[int, int]]:
    """构造论文式全局 LSL，所有卫星度数不超过四。"""
    links = _intra_orbit_edges()
    selected = {tuple(sorted(edge)) for edge in links}
    degree = {satellite: 2 for satellite in range(1, N_SATS + 1)}

    for orbit in range(N_ORBITS):
        cycle = _separation_cycle(orbit, maximum_separation)
        for phase in range(N_SATS_PER_ORBIT):
            source = _satellite(orbit, phase)
            if degree[source] >= 4:
                continue
            separation = cycle[phase % len(cycle)]
            target_orbit = (orbit + separation) % N_ORBITS
            candidates = (
                _satellite(target_orbit, target_phase)
                for target_phase in range(N_SATS_PER_ORBIT)
            )
            target = _nearest_candidate(
                source, candidates, positions, degree, selected
            )
            if target is None:
                continue
            edge = tuple(sorted((source, target)))
            selected.add(edge)
            links.append(edge)
            degree[source] += 1
            degree[target] += 1
    return links
