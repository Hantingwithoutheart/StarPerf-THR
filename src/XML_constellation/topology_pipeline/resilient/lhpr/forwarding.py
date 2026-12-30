"""LHPR Stage A 的严格下降单路径转发。"""

from __future__ import annotations

from dataclasses import dataclass
import math

from .state import SatelliteRouter


@dataclass(frozen=True)
class ForwardingResult:
    path: tuple[int, ...]
    reached: bool
    looped: bool
    reason: str


def _stable_index(flow_hash: int, current: int, group: int, size: int) -> int:
    value = (int(flow_hash) * 2_654_435_761 + int(current) * 1_103_515_245
             + int(group) * 12_345) & 0xFFFFFFFF
    return value % max(1, int(size))


def forward_single_path(routers: dict[int, SatelliteRouter], source: int,
                        destination_group: int, epoch: int, *, flow_hash: int = 0,
                        rank_epsilon: float = 1e-9,
                        maximum_hops: int | None = None,
                        local_link_prices: dict[int, dict[int, float]] | None = None,
                        destination_link_prices: dict[
                            tuple[int, int], dict[int, float]
                        ] | None = None,
                        preferred_next_hops: dict[tuple[int, int, int], int] | None = None,
                        switching_hysteresis: float = 0.0,
                        price_tolerance: float = 1e-12,
                        require_validated: bool = False) -> ForwardingResult:
    """逐跳执行本地FIB，并用包内rank保护异步状态下的无环性。"""
    current, group = int(source), int(destination_group)
    limit = int(maximum_hops or (len(routers) + 1))
    path, visited, previous_rank = [current], {current}, math.inf
    for _ in range(limit):
        router = routers.get(current)
        if router is None:
            return ForwardingResult(tuple(path), False, False, "unknown_satellite")
        route = router.routes.get(group)
        if route is None or route.epoch != int(epoch):
            return ForwardingResult(tuple(path), False, False, "no_route")
        if require_validated and not route.validated:
            return ForwardingResult(tuple(path), False, False, "unvalidated_route")
        if not route.rank + rank_epsilon < previous_rank:
            return ForwardingResult(tuple(path), False, False, "stale_rank")
        if group in router.landing_groups:
            return ForwardingResult(tuple(path), True, False, "reached")
        valid = []
        for neighbor in route.successors:
            advertised = router.neighbor_routes.get((neighbor, group))
            if (neighbor in router.links and advertised is not None
                    and advertised.epoch == int(epoch)
                    and (not require_validated or advertised.validated)
                    and advertised.attachment == route.attachment
                    and advertised.attachment_version == route.attachment_version
                    and advertised.rank + rank_epsilon < route.rank):
                valid.append(int(neighbor))
        if not valid:
            return ForwardingResult(tuple(path), False, False, "no_feasible_successor")
        valid.sort()
        prices = None
        if destination_link_prices:
            prices = destination_link_prices.get((current, group))
        elif local_link_prices:
            prices = local_link_prices.get(current)
        if prices is not None:
            best_price = min(float(prices.get(neighbor, 0.0)) for neighbor in valid)
            preferred = (
                preferred_next_hops.get((current, group, int(flow_hash)))
                if preferred_next_hops else None
            )
            if (
                preferred in valid
                and float(prices.get(preferred, 0.0))
                <= best_price + max(0.0, float(switching_hysteresis))
            ):
                valid = [int(preferred)]
            else:
                valid = [
                neighbor for neighbor in valid
                if float(prices.get(neighbor, 0.0)) <= best_price + price_tolerance
                ]
        following = valid[_stable_index(flow_hash, current, group, len(valid))]
        if following in visited:
            path.append(following)
            return ForwardingResult(tuple(path), False, True, "loop_detected")
        previous_rank, current = route.rank, following
        path.append(current)
        visited.add(current)
    return ForwardingResult(tuple(path), False, False, "hop_limit")
