"""预测拓扑设计与实际流量注入共用的地面端点映射。"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from src.XML_constellation.constellation_routing.routing_policy_plugin._routing_core import (
    EARTH_RADIUS_KM,
    DEFAULT_MIN_ELEVATION_DEG,
    max_slant_range_km,
    positions_to_cartesian,
    visible_satellites,
)


REGIONS_PATH = Path("data/ground_demand/regions_200.json")
GROUND_STATIONS_PATH = Path("data/GS.json")


def load_regions() -> list[dict]:
    with REGIONS_PATH.open(encoding="utf8") as handle:
        return json.load(handle)["regions"]


def load_ground_stations() -> list[tuple[str, dict]]:
    with GROUND_STATIONS_PATH.open(encoding="utf8") as handle:
        return list(json.load(handle).items())


def user_block_lon_lat(user_block: int, inclination: float) -> tuple[float, float]:
    """把 StarPerf 一度用户块编号转换为网格中心经纬度。"""
    latitude_rows = math.ceil(float(inclination)) * 2
    number_of_users = latitude_rows * 360
    user_block = int(user_block)
    if not 0 <= user_block < number_of_users:
        raise ValueError(f"user block {user_block} outside [0, {number_of_users})")
    row, column = divmod(user_block, 360)
    return -180.0 + column + 0.5, math.ceil(float(inclination)) - row - 0.5


def _surface_unit(longitude: float, latitude: float) -> np.ndarray:
    lon = math.radians(float(longitude))
    lat = math.radians(float(latitude))
    return np.array(
        [math.cos(lat) * math.cos(lon), math.cos(lat) * math.sin(lon), math.sin(lat)]
    )


def nearest_ground_station_by_region(
    regions: list[dict], ground_stations: list[tuple[str, dict]]
) -> np.ndarray:
    """返回零基 Region 到零基地面站的确定性映射。"""
    result = np.full(len(regions), -1, dtype=np.int16)
    station_points = np.asarray(
        [
            _surface_unit(float(data["lng"]), float(data["lat"]))
            for _, data in ground_stations
        ]
    )
    for region in regions:
        region_index = int(region["id"]) - 1
        point = _surface_unit(float(region["lng"]), float(region["lat"]))
        result[region_index] = int(np.argmin(np.linalg.norm(station_points - point, axis=1)))
    return result


def landing_satellites_by_ground_station(
    positions: np.ndarray,
    ground_stations: list[tuple[str, dict]],
    minimum_elevation_deg: float = DEFAULT_MIN_ELEVATION_DEG,
) -> tuple[tuple[int, ...], ...]:
    """返回每个地面站可见的零基卫星集合，按斜距从近到远排列。"""
    return tuple(
        tuple(
            int(value)
            for value in visible_satellites(
                positions,
                float(data["lng"]),
                float(data["lat"]),
                minimum_elevation_deg,
            )[0]
        )
        for _, data in ground_stations
    )


def nearest_visible_satellites_for_blocks(
    positions: np.ndarray,
    user_blocks: np.ndarray,
    inclination: float,
    minimum_elevation_deg: float = DEFAULT_MIN_ELEVATION_DEG,
    chunk_size: int = 256,
) -> np.ndarray:
    """批量复现实际注入中的“用户块→最近可见卫星”，返回零基 ID。"""
    blocks = np.asarray(user_blocks, dtype=int)
    result = np.full(blocks.shape, -1, dtype=np.int32)
    if blocks.size == 0:
        return result

    coordinates = np.asarray(
        [user_block_lon_lat(int(block), inclination) for block in blocks], dtype=float
    )
    longitude = np.radians(coordinates[:, 0])
    latitude = np.radians(coordinates[:, 1])
    ground = EARTH_RADIUS_KM * np.column_stack(
        (
            np.cos(latitude) * np.cos(longitude),
            np.cos(latitude) * np.sin(longitude),
            np.sin(latitude),
        )
    )
    satellite = positions_to_cartesian(positions)
    limits = np.asarray(
        max_slant_range_km(np.asarray(positions)[:, 2], minimum_elevation_deg),
        dtype=float,
    )

    for start in range(0, len(blocks), int(chunk_size)):
        stop = min(start + int(chunk_size), len(blocks))
        distances = np.linalg.norm(
            ground[start:stop, None, :] - satellite[None, :, :], axis=2
        )
        distances[distances > limits[None, :] + 1e-9] = np.inf
        nearest = np.argmin(distances, axis=1)
        valid = np.isfinite(distances[np.arange(stop - start), nearest])
        result[start:stop][valid] = nearest[valid]
    return result


def source_satellite_distribution_by_region(
    positions: np.ndarray,
    regions: list[dict],
    inclination: float,
    minimum_elevation_deg: float = DEFAULT_MIN_ELEVATION_DEG,
) -> tuple[tuple[tuple[int, float], ...], ...]:
    """按 Region 内用户块均匀采样，返回源卫星概率分布。"""
    number_of_users = math.ceil(float(inclination)) * 2 * 360
    blocks = sorted(
        {
            int(block)
            for region in regions
            for block in region.get("user_blocks", [])
            if 0 <= int(block) < number_of_users
        }
    )
    block_satellite = nearest_visible_satellites_for_blocks(
        positions,
        np.asarray(blocks, dtype=int),
        inclination,
        minimum_elevation_deg,
    )
    satellite_by_block = dict(zip(blocks, block_satellite.tolist()))

    distributions = []
    for region in regions:
        satellites = [
            satellite_by_block[int(block)]
            for block in region.get("user_blocks", [])
            if int(block) in satellite_by_block and satellite_by_block[int(block)] >= 0
        ]
        if not satellites:
            distributions.append(tuple())
            continue
        values, counts = np.unique(np.asarray(satellites, dtype=int), return_counts=True)
        total = float(counts.sum())
        distributions.append(
            tuple((int(value), float(count / total)) for value, count in zip(values, counts))
        )
    return tuple(distributions)
