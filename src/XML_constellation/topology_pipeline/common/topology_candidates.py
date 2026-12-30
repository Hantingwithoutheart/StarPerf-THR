"""动态拓扑共用的基础链路与候选边生成。

本模块只负责生成候选，不执行 SA、端口仲裁或 Exact 接受判断，避免
``healthy_dynamic_isl`` 与故障重连模块相互依赖。
"""

from __future__ import annotations

import numpy as np

from src.XML_constellation.constellation_traffic.ground_demand.pipeline_config import (
    MAX_ISL_DIST_KM,
    N_ORBITS,
    N_SATS_PER_ORBIT,
    SPEED_OF_LIGHT_KM_S,
)
from src.XML_constellation.constellation_traffic.ground_demand.traffic_clusters import (
    satellite_distance_km,
)


MAX_CANDIDATES_PER_CLUSTER = 160


def _satellite_orbit_phase(satellite: int) -> tuple[int, int]:
    """把从 1 开始的卫星编号转换为 ``(orbit, phase)``。"""
    return divmod(int(satellite) - 1, N_SATS_PER_ORBIT)


def _periodic_delta(first: int, second: int, period: int) -> int:
    """返回周期坐标上的最短无符号距离。"""
    difference = abs(int(first) - int(second))
    return min(difference, int(period) - difference)


def _signed_periodic_delta(first: int, second: int, period: int) -> int:
    """返回周期坐标上的最短有符号位移。"""
    difference = (int(second) - int(first)) % int(period)
    return difference - int(period) if difference > period / 2 else difference


def _ns_edges() -> list[tuple[int, int]]:
    """生成每条轨道内相邻 phase 的固定 N-S 环形链路。"""
    return [
        (
            orbit * N_SATS_PER_ORBIT + phase + 1,
            orbit * N_SATS_PER_ORBIT + (phase + 1) % N_SATS_PER_ORBIT + 1,
        )
        for orbit in range(N_ORBITS)
        for phase in range(N_SATS_PER_ORBIT)
    ]


def _candidate_pairs(
    cluster: dict,
    positions: np.ndarray,
    delay_reference: float,
    existing_edges: set[tuple[int, int]],
) -> list[tuple[int, int]]:
    """分类型保留 cluster 候选边，降低方向和长度的选择偏置。"""
    rows = []
    satellites = list(map(int, cluster["satellites"]))
    node_load = {
        satellite: float(load)
        for satellite, load in zip(satellites, cluster.get("normalized_load", []))
    }
    for index, first in enumerate(satellites):
        orbit_a, phase_a = _satellite_orbit_phase(first)
        for second in satellites[index + 1 :]:
            orbit_b, phase_b = _satellite_orbit_phase(second)
            orbit_delta = _periodic_delta(orbit_a, orbit_b, N_ORBITS)
            phase_signed = _signed_periodic_delta(
                phase_a, phase_b, N_SATS_PER_ORBIT
            )
            phase_delta = abs(phase_signed)
            if orbit_delta == 0 or orbit_delta > 9 or phase_delta > 8:
                continue
            edge = tuple(sorted((first, second)))
            if edge in existing_edges:
                continue
            distance = satellite_distance_km(positions, first, second)
            if distance > MAX_ISL_DIST_KM:
                continue
            grid_span = orbit_delta + phase_delta
            shortcut = grid_span - distance / (
                delay_reference * SPEED_OF_LIGHT_KM_S
            )
            orbit_signed = _signed_periodic_delta(orbit_a, orbit_b, N_ORBITS)
            direction = orbit_signed * phase_signed
            hotness = node_load.get(first, 0.0) + node_load.get(second, 0.0)
            rows.append((first, second, distance, shortcut, hotness, direction))

    # 每类独立取 Top-K 后去重，由上层优化器决定最终组合。
    selected: dict[tuple[int, int], tuple[int, int]] = {}
    categories = (
        (rows, 48, lambda row: row[3]),
        (rows, 32, lambda row: -row[2]),
        (rows, 32, lambda row: row[4]),
        ([row for row in rows if row[5] > 0], 24, lambda row: row[3]),
        ([row for row in rows if row[5] < 0], 24, lambda row: row[3]),
    )
    for pool, quota, key in categories:
        for row in sorted(pool, key=key, reverse=True)[:quota]:
            edge = tuple(sorted((int(row[0]), int(row[1]))))
            selected[edge] = edge
    return list(selected.values())[:MAX_CANDIDATES_PER_CLUSTER]
