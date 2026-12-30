"""StarPerf XML 星座路由插件共享核心。

The public plug-ins in this directory use StarPerf's five-argument interface,
while traffic experiments need to route many requests against the same
timeslot.  This module contains the common, zero-based implementation so both
call paths use exactly the same algorithms without repeatedly reading HDF5.

``unified_path`` 是预测、拓扑设计和系统评估共用的主路由：传播时延、
跳数和预测链路压力使用同一套归一化代价。Dijkstra、BFS 和 Greedy 只保留为
独立诊断基线，不参与 ``load_prev`` 的生成。
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import heapq
import math
import os
from typing import Callable, Iterable, Sequence

import h5py
import numpy as np


EARTH_RADIUS_KM = 6371.0
LIGHT_SPEED_KM_S = 299_792.458
DEFAULT_MIN_ELEVATION_DEG = 25.0

# 统一路由和拓扑优化必须共用这组权重，避免设计目标与实际路由分叉。
UNIFIED_WEIGHT_DELAY = 0.45
UNIFIED_WEIGHT_HOPS = 0.25
UNIFIED_WEIGHT_LOAD = 0.30
UNIFIED_LOAD_POWER = 2.0
UNIFIED_WEIGHT_DOWNLINK = 0.20
UNIFIED_DOWNLINK_POWER = 2.0
UNIFIED_ASSIGNMENT_ROUNDS = 3

LoadProvider = Callable[[int, int], float]


def _cartesian(lon_deg: float, lat_deg: float, altitude_km: float) -> np.ndarray:
    """Return an Earth-centred Cartesian point in kilometres."""
    lon = math.radians(float(lon_deg))
    lat = math.radians(float(lat_deg))
    radius = EARTH_RADIUS_KM + float(altitude_km)
    return np.array(
        [
            radius * math.cos(lat) * math.cos(lon),
            radius * math.cos(lat) * math.sin(lon),
            radius * math.sin(lat),
        ],
        dtype=float,
    )


def positions_to_cartesian(positions: np.ndarray) -> np.ndarray:
    """Convert an ``(N, 3)`` ``[lon, lat, altitude_km]`` matrix to Cartesian."""
    positions = np.asarray(positions, dtype=float)
    lon = np.radians(positions[:, 0])
    lat = np.radians(positions[:, 1])
    radius = EARTH_RADIUS_KM + positions[:, 2]
    cos_lat = np.cos(lat)
    return np.column_stack(
        (
            radius * cos_lat * np.cos(lon),
            radius * cos_lat * np.sin(lon),
            radius * np.sin(lat),
        )
    )


def max_slant_range_km(altitude_km: np.ndarray | float,
                       minimum_elevation_deg: float) -> np.ndarray | float:
    """Maximum ground-to-satellite slant range for an elevation constraint."""
    altitude = np.asarray(altitude_km, dtype=float)
    elevation = math.radians(float(minimum_elevation_deg))
    value = (
        np.sqrt(
            (EARTH_RADIUS_KM + altitude) ** 2
            - (EARTH_RADIUS_KM * math.cos(elevation)) ** 2
        )
        - EARTH_RADIUS_KM * math.sin(elevation)
    )
    return float(value) if value.ndim == 0 else value


def visible_satellites(
    positions: np.ndarray,
    ground_lon: float,
    ground_lat: float,
    minimum_elevation_deg: float = DEFAULT_MIN_ELEVATION_DEG,
    cartesian_positions: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return visible zero-based satellite IDs and their slant ranges.

    Visibility is calculated from the same minimum-elevation geometry for
    source uplinks and target downlinks.  This replaces the inconsistent
    800-km and 1900-km surface-distance thresholds previously used by routing
    and traffic code.
    """
    positions = np.asarray(positions, dtype=float)
    sat_xyz = (
        positions_to_cartesian(positions)
        if cartesian_positions is None
        else np.asarray(cartesian_positions, dtype=float)
    )
    ground_xyz = _cartesian(ground_lon, ground_lat, 0.0)
    ranges = np.linalg.norm(sat_xyz - ground_xyz, axis=1)
    limits = max_slant_range_km(positions[:, 2], minimum_elevation_deg)
    ids = np.flatnonzero(ranges <= limits + 1e-9)
    if ids.size:
        ids = ids[np.argsort(ranges[ids], kind="stable")]
    return ids.astype(int), ranges[ids]


def path_delay_seconds(delay: np.ndarray, path: Sequence[int]) -> float:
    """Sum HDF5 ISL delays along a zero-based satellite path."""
    if len(path) < 2:
        return 0.0
    return float(sum(delay[a + 1, b + 1] for a, b in zip(path, path[1:])))


def unified_cost_values(
    delay_seconds: np.ndarray,
    normalized_load: np.ndarray | float,
    delay_reference_seconds: float,
) -> np.ndarray:
    """计算统一的无量纲链路代价。

    ``normalized_load`` 是相对 Global-LSL 共享峰值的预测链路压力；大于
    1 表示候选拓扑比基线峰值更拥塞。负载使用平方惩罚。
    """
    reference = max(float(delay_reference_seconds), 1e-15)
    # 共享基线归一化后允许大于 1；这表示候选拓扑比 Global-LSL 基线更拥塞。
    load = np.maximum(np.asarray(normalized_load, dtype=float), 0.0)
    return (
        UNIFIED_WEIGHT_DELAY * np.asarray(delay_seconds, dtype=float) / reference
        + UNIFIED_WEIGHT_HOPS
        + UNIFIED_WEIGHT_LOAD * np.power(load, UNIFIED_LOAD_POWER)
    )


def unified_downlink_cost_values(normalized_load: np.ndarray | float) -> np.ndarray:
    """返回落地卫星的无量纲终端代价。

    ``normalized_load`` 是预测下行流量与有效 downlink 容量之比。平方项让
    多落地点路由主动避开少数高压卫星，同时不会像最大值硬门控那样只关注
    单个极端节点。
    """
    load = np.maximum(np.asarray(normalized_load, dtype=float), 0.0)
    return UNIFIED_WEIGHT_DOWNLINK * np.power(load, UNIFIED_DOWNLINK_POWER)


def load_predicted_link_pressure(timeslot: int, number_of_satellites: int) -> np.ndarray:
    """读取 ``load_prev`` 并返回 1-based 对称矩阵。

    第一个时隙或尚未生成预测负载时返回零矩阵，使标准路由插件仍可独立运行。
    """
    matrix = np.zeros(
        (int(number_of_satellites) + 1, int(number_of_satellites) + 1),
        dtype=np.float32,
    )
    path = os.path.join(
        "data", "ground_demand", "load_prev", f"timeslot_{int(timeslot)}.npz"
    )
    if not os.path.exists(path):
        return matrix
    with np.load(path) as data:
        first = data["edge_u"].astype(int)
        second = data["edge_v"].astype(int)
        pressure = data["normalized_load"].astype(float)
    valid = (
        (first >= 1)
        & (first <= number_of_satellites)
        & (second >= 1)
        & (second <= number_of_satellites)
    )
    first, second, pressure = first[valid], second[valid], pressure[valid]
    matrix[first, second] = pressure
    matrix[second, first] = pressure
    return matrix


def load_predicted_downlink_pressure(
    timeslot: int, number_of_satellites: int
) -> np.ndarray:
    """读取 ``load_prev`` 中按卫星保存的预测 downlink pressure。"""
    result = np.zeros(int(number_of_satellites), dtype=np.float32)
    path = os.path.join(
        "data", "ground_demand", "load_prev", f"timeslot_{int(timeslot)}.npz"
    )
    if not os.path.exists(path):
        return result
    with np.load(path) as data:
        if "normalized_downlink_load" not in data:
            return result
        values = np.asarray(data["normalized_downlink_load"], dtype=float)
    count = min(result.size, values.size)
    result[:count] = np.maximum(values[:count], 0.0)
    return result


def load_prediction_delay_reference(timeslot: int) -> float | None:
    """读取目标时隙与所有候选拓扑共享的 Global-LSL delay 参考值。"""
    path = os.path.join(
        "data", "ground_demand", "load_prev", f"timeslot_{int(timeslot)}.npz"
    )
    if not os.path.exists(path):
        return None
    with np.load(path) as data:
        if "delay_reference" not in data:
            return None
        return float(data["delay_reference"])


@dataclass
class RoutingContext:
    """Immutable per-timeslot topology/geometry plus lazy route-tree caches."""

    delay: np.ndarray
    positions: np.ndarray
    number_of_orbits: int
    satellites_per_orbit: int
    minimum_elevation_deg: float = DEFAULT_MIN_ELEVATION_DEG
    normalized_link_load: np.ndarray | None = field(default=None, repr=False)
    normalized_downlink_load: np.ndarray | None = field(default=None, repr=False)
    delay_reference_seconds: float | None = None
    adjacency: tuple[tuple[int, ...], ...] = field(init=False)
    cartesian_positions: np.ndarray = field(init=False, repr=False)
    grid_hop_delay_s: float = field(init=False)
    _dijkstra_trees: dict[tuple[int, ...], tuple[np.ndarray, np.ndarray]] = field(
        default_factory=dict, init=False, repr=False
    )
    _bfs_trees: dict[tuple[int, ...], tuple[np.ndarray, np.ndarray]] = field(
        default_factory=dict, init=False, repr=False
    )
    _unified_trees: dict[tuple[int, ...], tuple[np.ndarray, np.ndarray]] = field(
        default_factory=dict, init=False, repr=False
    )

    def __post_init__(self) -> None:
        self.delay = np.asarray(self.delay, dtype=float)
        self.positions = np.asarray(self.positions, dtype=float)
        expected = self.number_of_orbits * self.satellites_per_orbit
        if self.positions.shape != (expected, 3):
            raise ValueError(
                f"positions must have shape ({expected}, 3), got {self.positions.shape}"
            )
        if self.delay.shape != (expected + 1, expected + 1):
            raise ValueError(
                f"delay must have shape ({expected + 1}, {expected + 1}), "
                f"got {self.delay.shape}"
            )
        if np.any(self.delay < 0):
            raise ValueError("delay matrix cannot contain negative values")

        adjacency: list[tuple[int, ...]] = []
        for sat in range(expected):
            neighbors = np.flatnonzero(self.delay[sat + 1, 1:] > 0)
            adjacency.append(tuple(int(value) for value in neighbors))
        self.adjacency = tuple(adjacency)
        self.cartesian_positions = positions_to_cartesian(self.positions)
        self.grid_hop_delay_s = self._estimate_grid_hop_delay()
        if self.delay_reference_seconds is None:
            self.delay_reference_seconds = self.grid_hop_delay_s
        elif float(self.delay_reference_seconds) <= 0:
            raise ValueError("delay_reference_seconds must be positive")
        self.set_normalized_link_load(self.normalized_link_load)
        self.set_normalized_downlink_load(self.normalized_downlink_load)

    @property
    def number_of_satellites(self) -> int:
        return self.number_of_orbits * self.satellites_per_orbit

    def orbit_phase(self, satellite: int) -> tuple[int, int]:
        """Convert a zero-based satellite ID to zero-based ``(orbit, phase)``."""
        return divmod(int(satellite), self.satellites_per_orbit)

    def manhattan_hops(self, first: int, second: int) -> int:
        """Ring-aware +Grid Manhattan distance in orbit/phase coordinates."""
        orbit_a, phase_a = self.orbit_phase(first)
        orbit_b, phase_b = self.orbit_phase(second)
        orbit_delta = abs(orbit_a - orbit_b)
        phase_delta = abs(phase_a - phase_b)
        orbit_delta = min(orbit_delta, self.number_of_orbits - orbit_delta)
        phase_delta = min(
            phase_delta, self.satellites_per_orbit - phase_delta
        )
        return int(orbit_delta + phase_delta)

    def edge_delay(self, first: int, second: int) -> float:
        return float(self.delay[int(first) + 1, int(second) + 1])

    def set_normalized_link_load(self, values: np.ndarray | None) -> None:
        """配置统一路由使用的预测链路压力，并清除相关缓存。"""
        if values is None:
            matrix = np.zeros_like(self.delay, dtype=np.float32)
        else:
            matrix = np.asarray(values, dtype=np.float32)
            if matrix.shape != self.delay.shape:
                raise ValueError(
                    "normalized_link_load must have the same shape as delay"
                )
            if np.any(matrix < 0):
                raise ValueError("normalized_link_load cannot contain negatives")
            matrix = np.maximum(matrix, 0.0)
        self.normalized_link_load = matrix
        self._unified_trees.clear()

    def set_normalized_downlink_load(self, values: np.ndarray | None) -> None:
        """配置多落地点选择使用的预测 downlink pressure。"""
        if values is None:
            vector = np.zeros(self.number_of_satellites, dtype=np.float32)
        else:
            vector = np.asarray(values, dtype=np.float32)
            if vector.shape != (self.number_of_satellites,):
                raise ValueError(
                    "normalized_downlink_load must have one value per satellite"
                )
            if np.any(vector < 0):
                raise ValueError("normalized_downlink_load cannot contain negatives")
            vector = np.maximum(vector, 0.0)
        self.normalized_downlink_load = vector
        self._unified_trees.clear()

    def unified_edge_cost(self, first: int, second: int) -> float:
        """返回与拓扑 synthetic cost 完全一致的单边代价。"""
        return float(
            unified_cost_values(
                self.edge_delay(first, second),
                self.normalized_link_load[int(first) + 1, int(second) + 1],
                self.delay_reference_seconds,
            )
        )

    def unified_downlink_cost(self, satellite: int) -> float:
        return float(
            unified_downlink_cost_values(
                self.normalized_downlink_load[int(satellite)]
            )
        )

    def visible_satellites(self, ground_lon: float, ground_lat: float) -> np.ndarray:
        ids, _ = visible_satellites(
            self.positions,
            ground_lon,
            ground_lat,
            self.minimum_elevation_deg,
            self.cartesian_positions,
        )
        return ids

    def nearest_visible_satellite(self, ground_lon: float, ground_lat: float) -> int | None:
        visible = self.visible_satellites(ground_lon, ground_lat)
        return int(visible[0]) if visible.size else None

    def ground_slant_delay(self, satellite: int, ground_lon: float,
                           ground_lat: float) -> float:
        ground = _cartesian(ground_lon, ground_lat, 0.0)
        distance = np.linalg.norm(self.cartesian_positions[int(satellite)] - ground)
        return float(distance / LIGHT_SPEED_KM_S)

    def _estimate_grid_hop_delay(self) -> float:
        """Median delay of active one-step +Grid edges in this topology."""
        grid_delays: list[float] = []
        all_delays: list[float] = []
        for first, neighbors in enumerate(self.adjacency):
            for second in neighbors:
                if second <= first:
                    continue
                value = self.edge_delay(first, second)
                all_delays.append(value)
                if self.manhattan_hops(first, second) == 1:
                    grid_delays.append(value)
        values = grid_delays or all_delays
        if not values:
            raise ValueError("topology has no active ISL edges")
        return float(np.median(values))

    def shortest_delay_tree(
        self, landing_satellites: Iterable[int]
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return distance and next-hop arrays from every node to a landing set."""
        targets = _normalise_targets(landing_satellites, self.number_of_satellites)
        cached = self._dijkstra_trees.get(targets)
        if cached is not None:
            return cached

        distance = np.full(self.number_of_satellites, np.inf, dtype=float)
        next_hop = np.full(self.number_of_satellites, -1, dtype=np.int32)
        queue: list[tuple[float, int]] = []
        for target in targets:
            distance[target] = 0.0
            heapq.heappush(queue, (0.0, target))

        # The topology is undirected, so running Dijkstra outward from all
        # landing satellites gives the shortest route to the set for every
        # possible source in a single traversal.
        while queue:
            current_distance, current = heapq.heappop(queue)
            if current_distance > distance[current] + 1e-15:
                continue
            for neighbor in self.adjacency[current]:
                candidate = current_distance + self.edge_delay(current, neighbor)
                if candidate + 1e-15 < distance[neighbor]:
                    distance[neighbor] = candidate
                    next_hop[neighbor] = current
                    heapq.heappush(queue, (candidate, neighbor))

        self._dijkstra_trees[targets] = (distance, next_hop)
        return distance, next_hop

    def least_hop_tree(
        self, landing_satellites: Iterable[int]
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return hop-count and next-hop arrays from every node to a landing set."""
        targets = _normalise_targets(landing_satellites, self.number_of_satellites)
        cached = self._bfs_trees.get(targets)
        if cached is not None:
            return cached

        hops = np.full(self.number_of_satellites, -1, dtype=np.int32)
        next_hop = np.full(self.number_of_satellites, -1, dtype=np.int32)
        queue: deque[int] = deque()
        for target in targets:
            hops[target] = 0
            queue.append(target)

        while queue:
            current = queue.popleft()
            for neighbor in self.adjacency[current]:
                if hops[neighbor] >= 0:
                    continue
                hops[neighbor] = hops[current] + 1
                next_hop[neighbor] = current
                queue.append(neighbor)

        self._bfs_trees[targets] = (hops, next_hop)
        return hops, next_hop

    def shortest_unified_tree(
        self, landing_satellites: Iterable[int]
    ) -> tuple[np.ndarray, np.ndarray]:
        """返回统一代价下，从所有节点到落地集合的最短路径树。"""
        targets = _normalise_targets(landing_satellites, self.number_of_satellites)
        cached = self._unified_trees.get(targets)
        if cached is not None:
            return cached

        distance = np.full(self.number_of_satellites, np.inf, dtype=float)
        next_hop = np.full(self.number_of_satellites, -1, dtype=np.int32)
        queue: list[tuple[float, int]] = []
        for target in targets:
            terminal_cost = self.unified_downlink_cost(target)
            distance[target] = terminal_cost
            heapq.heappush(queue, (terminal_cost, target))

        while queue:
            current_distance, current = heapq.heappop(queue)
            if current_distance > distance[current] + 1e-15:
                continue
            for neighbor in self.adjacency[current]:
                candidate = current_distance + self.unified_edge_cost(
                    current, neighbor
                )
                if candidate + 1e-15 < distance[neighbor]:
                    distance[neighbor] = candidate
                    next_hop[neighbor] = current
                    heapq.heappush(queue, (candidate, neighbor))

        self._unified_trees[targets] = (distance, next_hop)
        return distance, next_hop


def _normalise_targets(targets: Iterable[int], number_of_satellites: int) -> tuple[int, ...]:
    result = tuple(sorted({int(value) for value in targets}))
    if not result:
        raise ValueError("landing satellite set cannot be empty")
    if result[0] < 0 or result[-1] >= number_of_satellites:
        raise ValueError("landing satellite ID outside topology")
    return result


def _reconstruct_path(source: int, targets: set[int], next_hop: np.ndarray,
                      number_of_satellites: int) -> list[int]:
    source = int(source)
    if source in targets:
        return [source]
    if next_hop[source] < 0:
        return []
    path = [source]
    current = source
    for _ in range(number_of_satellites):
        current = int(next_hop[current])
        if current < 0:
            return []
        path.append(current)
        if current in targets:
            return path
    return []


def dijkstra_path(context: RoutingContext, source: int,
                  landing_satellites: Iterable[int]) -> list[int]:
    """Globally minimum-ISL-delay path to any valid landing satellite."""
    targets_tuple = _normalise_targets(
        landing_satellites, context.number_of_satellites
    )
    distance, next_hop = context.shortest_delay_tree(targets_tuple)
    if not np.isfinite(distance[int(source)]):
        return []
    return _reconstruct_path(
        int(source), set(targets_tuple), next_hop, context.number_of_satellites
    )


def bfs_path(context: RoutingContext, source: int,
             landing_satellites: Iterable[int]) -> list[int]:
    """Globally minimum-hop path to any valid landing satellite."""
    targets_tuple = _normalise_targets(
        landing_satellites, context.number_of_satellites
    )
    hops, next_hop = context.least_hop_tree(targets_tuple)
    if hops[int(source)] < 0:
        return []
    return _reconstruct_path(
        int(source), set(targets_tuple), next_hop, context.number_of_satellites
    )


def unified_path(
    context: RoutingContext,
    source: int,
    landing_satellites: Iterable[int],
) -> list[int]:
    """按 delay、hops 和预测链路压力的统一代价选择全局最短路径。"""
    targets_tuple = _normalise_targets(
        landing_satellites, context.number_of_satellites
    )
    distance, next_hop = context.shortest_unified_tree(targets_tuple)
    if not np.isfinite(distance[int(source)]):
        return []
    return _reconstruct_path(
        int(source), set(targets_tuple), next_hop, context.number_of_satellites
    )


def greedy_path(
    context: RoutingContext,
    source: int,
    landing_satellites: Iterable[int],
    *,
    anchor: int | None = None,
    load_provider: LoadProvider | None = None,
    max_hops: int | None = None,
) -> list[int]:
    """Delay-aware local greedy path using ring Manhattan progress.

    ``load_provider`` is deliberately optional.  The present experiment passes
    no provider, retaining the extension point without consuming uncalibrated
    load data.  If supplied later, it must return an additive penalty in
    seconds so it shares the cost's physical unit.
    """
    targets_tuple = _normalise_targets(
        landing_satellites, context.number_of_satellites
    )
    targets = set(targets_tuple)
    source = int(source)
    if source in targets:
        return [source]

    if anchor is None:
        anchor = min(
            targets,
            key=lambda target: (context.manhattan_hops(source, target), target),
        )
    anchor = int(anchor)
    if anchor not in targets:
        raise ValueError("greedy anchor must belong to the landing set")

    max_grid_hops = context.number_of_orbits // 2 + context.satellites_per_orbit // 2
    limit = int(max_hops) if max_hops is not None else 2 * max_grid_hops + 8
    path = [source]
    visited = {source}
    current = source

    for _ in range(limit):
        direct = [
            neighbor
            for neighbor in context.adjacency[current]
            if neighbor in targets and neighbor not in visited
        ]
        if direct:
            next_satellite = min(
                direct,
                key=lambda value: (context.edge_delay(current, value), value),
            )
        else:
            unvisited = [
                neighbor
                for neighbor in context.adjacency[current]
                if neighbor not in visited
            ]
            if not unvisited:
                return []

            def score(candidate: int) -> tuple[float, int, float, int]:
                """Estimate the best route visible within two local hops.

                Evaluating every first hop is essential for a corridor
                shortcut such as ``H: 12 -> 13 -> 8``: the first hop appears
                to move away from the target but exposes a valuable long link
                on the second hop.  Degree is at most four, so this remains a
                constant-size local operation rather than a graph search.
                """
                edge = context.edge_delay(current, candidate)
                remaining = context.manhattan_hops(candidate, anchor)
                estimated = edge + remaining * context.grid_hop_delay_s
                for second in context.adjacency[candidate]:
                    if second == current or second in visited:
                        continue
                    if second in targets:
                        second_estimate = edge + context.edge_delay(candidate, second)
                    else:
                        second_remaining = context.manhattan_hops(second, anchor)
                        second_estimate = (
                            edge
                            + context.edge_delay(candidate, second)
                            + second_remaining * context.grid_hop_delay_s
                        )
                    estimated = min(estimated, second_estimate)
                if load_provider is not None:
                    estimated += float(load_provider(current, candidate))
                return estimated, remaining, edge, candidate

            next_satellite = min(unvisited, key=score)

        path.append(next_satellite)
        visited.add(next_satellite)
        current = next_satellite
        if current in targets:
            return path

    return []


def load_routing_context(
    constellation_name: str,
    shell,
    timeslot: int,
    minimum_elevation_deg: float = DEFAULT_MIN_ELEVATION_DEG,
    use_predicted_load: bool = False,
) -> RoutingContext:
    """Read one HDF5 timeslot and construct a reusable routing context."""
    path = os.path.join("data", "XML_constellation", f"{constellation_name}.h5")
    with h5py.File(path, "r") as handle:
        delay = np.asarray(
            handle["delay"][shell.shell_name][f"timeslot{int(timeslot)}"],
            dtype=float,
        )
        # Position datasets are stored as HDF5 byte strings by the original
        # constellation generator.  Read first, then cast: h5py cannot always
        # perform this conversion directly into a float destination buffer.
        positions = np.asarray(
            handle["position"][shell.shell_name][f"timeslot{int(timeslot)}"]
        ).astype(float)
    number_of_satellites = int(shell.number_of_orbits) * int(
        shell.number_of_satellite_per_orbit
    )
    return RoutingContext(
        delay=delay,
        positions=positions,
        number_of_orbits=int(shell.number_of_orbits),
        satellites_per_orbit=int(shell.number_of_satellite_per_orbit),
        minimum_elevation_deg=float(minimum_elevation_deg),
        normalized_link_load=(
            load_predicted_link_pressure(timeslot, number_of_satellites)
            if use_predicted_load
            else None
        ),
        delay_reference_seconds=(
            load_prediction_delay_reference(timeslot)
            if use_predicted_load
            else None
        ),
    )


def route_between_users(
    constellation_name: str,
    source_user,
    target_user,
    shell,
    timeslot: int,
    algorithm: str,
) -> list[str]:
    """Shared adapter implementing StarPerf's routing-policy interface."""
    context = load_routing_context(
        constellation_name,
        shell,
        timeslot,
        use_predicted_load=algorithm == "unified",
    )
    source = context.nearest_visible_satellite(
        float(source_user.longitude), float(source_user.latitude)
    )
    landing = context.visible_satellites(
        float(target_user.longitude), float(target_user.latitude)
    )
    if source is None or landing.size == 0:
        return []

    if algorithm == "greedy":
        anchor = int(landing[0])
        path = greedy_path(context, source, landing, anchor=anchor)
    elif algorithm == "dijkstra":
        path = dijkstra_path(context, source, landing)
    elif algorithm == "bfs":
        path = bfs_path(context, source, landing)
    elif algorithm == "unified":
        path = unified_path(context, source, landing)
    else:
        raise ValueError(f"unknown routing algorithm: {algorithm}")
    return [f"satellite_{satellite + 1}" for satellite in path]
