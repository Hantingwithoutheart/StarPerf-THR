"""带加性 Hop 预算的无环分布式转发。

数据包携带剩余额外跳数 b。若本星到目的组的结构距离为 D(v)，转发到
邻居 u 消耗 c(v,u) = 1 + D(u) - D(v)。三角不等式保证 c >= 0。
转发后 b' = b-c，因此扩展势函数 D(u)+b' = D(v)+b-1 每跳严格下降，
既保证无环，也保证最终路径不超过源端最短跳数加初始预算。
"""

from __future__ import annotations

from dataclasses import dataclass
import math

from .forwarding import _stable_index
from .state import SatelliteRouter


@dataclass(frozen=True)
class BoundedForwardingResult:
    path: tuple[int, ...]
    reached: bool
    looped: bool
    reason: str
    initial_budget: int
    remaining_budget: int
    additive_stretch: int


def forward_bounded_stretch(
    routers: dict[int, SatelliteRouter],
    source: int,
    destination_group: int,
    epoch: int,
    *,
    extra_hop_budget: int,
    flow_hash: int = 0,
    destination_link_prices: dict[tuple[int, int], dict[int, float]] | None = None,
    preferred_next_hops: dict[tuple[int, int, int], int] | None = None,
    switching_hysteresis: float = 0.0,
    use_budget_without_price: bool = False,
    rank_epsilon: float = 1e-9,
    maximum_hops: int | None = None,
) -> BoundedForwardingResult:
    """仅依靠本地路由条目与邻居公告执行 Bounded-Stretch 转发。"""
    current, group = int(source), int(destination_group)
    initial_budget = max(0, int(extra_hop_budget))
    remaining_budget = initial_budget
    limit = int(maximum_hops or (len(routers) + initial_budget + 1))
    path, visited = [current], {current}
    source_distance = None
    detour_used = False
    expected_distance: int | None = None

    for _ in range(limit):
        router = routers.get(current)
        route = router.routes.get(group) if router is not None else None
        if router is None:
            reason = "unknown_satellite"
            break
        if route is None or route.epoch != int(epoch) or not route.validated:
            reason = "no_validated_route"
            break
        current_distance = int(round(route.rank))
        if abs(route.rank - current_distance) > rank_epsilon:
            reason = "non_integral_structural_rank"
            break
        # 上一跳依据邻居公告作出的判断，必须与本节点当前已安装状态一致。
        # 异步更新期间若不一致则安全失败，不能混用两代势函数继续转发。
        if expected_distance is not None and current_distance != expected_distance:
            reason = "stale_neighbor_rank"
            break
        if source_distance is None:
            source_distance = current_distance
        if group in router.landing_groups:
            actual = len(path) - 1
            return BoundedForwardingResult(
                tuple(path), True, False, "reached", initial_budget,
                remaining_budget, actual - int(source_distance),
            )

        feasible: list[tuple[int, int, int]] = []
        for neighbor in router.links:
            if neighbor in visited:
                continue
            advertised = router.neighbor_routes.get((neighbor, group))
            if (
                advertised is None
                or advertised.epoch != int(epoch)
                or not advertised.validated
            ):
                continue
            neighbor_distance = int(round(advertised.rank))
            if abs(advertised.rank - neighbor_distance) > rank_epsilon:
                continue
            slack_cost = 1 + neighbor_distance - current_distance
            if detour_used and slack_cost > 0:
                continue
            if 0 <= slack_cost <= remaining_budget:
                if (
                    slack_cost > 0
                    and not any(successor not in visited
                                for successor in advertised.successors)
                ):
                    continue
                next_potential = neighbor_distance + remaining_budget - slack_cost
                if next_potential == current_distance + remaining_budget - 1:
                    feasible.append((
                        int(neighbor), int(slack_cost), int(neighbor_distance)
                    ))
        if not feasible:
            reason = "no_budget_feasible_successor"
            break

        prices = (
            destination_link_prices.get((current, group), {})
            if destination_link_prices else {}
        )
        if prices:
            best_price = min(
                float(prices.get(node, math.inf)) for node, _cost, _rank in feasible
            )
            preferred = (
                preferred_next_hops.get((current, group, int(flow_hash)))
                if preferred_next_hops else None
            )
            preferred_row = next(
                (row for row in feasible if row[0] == preferred), None
            )
            if (
                preferred_row is not None
                and float(prices.get(preferred, math.inf))
                <= best_price + max(0.0, float(switching_hysteresis))
            ):
                feasible = [preferred_row]
            else:
                feasible = [
                    row for row in feasible
                    if float(prices.get(row[0], math.inf)) <= best_price + 1e-12
                ]
        elif not use_budget_without_price:
            minimum_cost = min(cost for _node, cost, _rank in feasible)
            feasible = [row for row in feasible if row[1] == minimum_cost]

        feasible.sort()
        following, cost, expected_distance = feasible[
            _stable_index(flow_hash, current, group, len(feasible))
        ]
        if following in visited:
            path.append(following)
            return BoundedForwardingResult(
                tuple(path), False, True, "loop_invariant_violation",
                initial_budget, remaining_budget, -1,
            )
        remaining_budget -= cost
        detour_used = detour_used or cost > 0
        current = following
        path.append(current)
        visited.add(current)
    else:
        reason = "hop_limit"
    return BoundedForwardingResult(
        tuple(path), False, False, reason, initial_budget, remaining_budget, -1
    )
