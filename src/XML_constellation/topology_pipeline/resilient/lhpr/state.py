"""LHPR 单星本地状态。

该模块故意不接收全局邻接矩阵、全局负载或最短路结果。每颗卫星仅保存
本地链路、自己的目的条目，以及最近收到的邻居公告。
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math


@dataclass(frozen=True)
class LocalLink:
    """一条由本星可直接观测的链路。"""
    neighbor: int
    propagation_delay_s: float
    structural_cost: float = 1.0


@dataclass(frozen=True)
class AdvertisedRoute:
    """邻居针对一个目的组发布的紧凑距离条目。"""
    epoch: int
    group: int
    rank: float
    sent_round: int
    expires_round: int
    intent_hops_left: int = 0
    validated: bool = True
    # 路由最终依赖的真实Landing；目的组ID本身始终稳定。
    attachment: int | None = None
    attachment_version: int = -1
    # 可选的下一跳证书；Bounded-Stretch 用它排除会立即折返的绕行。
    successors: tuple[int, ...] = ()


@dataclass(frozen=True)
class RouteEntry:
    """卫星自己安装的目的组结构路由。"""
    epoch: int
    group: int
    rank: float
    feasible_distance: float
    successors: tuple[int, ...]
    learned_round: int
    is_landing: bool = False
    validated: bool = True
    attachment: int | None = None
    attachment_version: int = -1


@dataclass(frozen=True)
class AdvertisementEntry:
    group: int
    rank: float
    # LHR链路意图的剩余优先传播半径；不包含全局路径或流量轨迹。
    intent_hops_left: int = 0
    validated: bool = True
    attachment: int | None = None
    attachment_version: int = -1
    successors: tuple[int, ...] = ()


@dataclass(frozen=True)
class ControlMessage:
    """一次邻居间逻辑控制消息；多个目的条目共享消息头。"""
    sender: int
    receiver: int
    epoch: int
    sent_round: int
    entries: tuple[AdvertisementEntry, ...]

    @property
    def byte_size(self) -> int:
        # 12 B消息头；每条记录增加Landing attachment及其版本，共20 B。
        # 所有对照方法使用相同记录格式，避免低估增量机制的控制成本。
        return 12 + sum(20 + 2 * len(item.successors) for item in self.entries)


@dataclass
class SatelliteRouter:
    """只允许通过邻居公告更新的单星路由器。"""
    satellite: int
    links: dict[int, LocalLink]
    landing_groups: frozenset[int] = frozenset()
    epoch: int = -1
    routes: dict[int, RouteEntry] = field(default_factory=dict)
    neighbor_routes: dict[tuple[int, int], AdvertisedRoute] = field(default_factory=dict)
    changed_groups: set[int] = field(default_factory=set)
    intent_hops: dict[int, int] = field(default_factory=dict)
    feasible_distances: dict[int, float] = field(default_factory=dict)
    # 收到当前epoch的可信Landing证书后，本组进入本地验证传播前沿。
    validation_priority_groups: set[int] = field(default_factory=set)

    def begin_epoch(self, epoch: int, landing_groups: frozenset[int]) -> None:
        """安装新时隙的shadow版本；旧版本公告随后到达也会被拒绝。"""
        self.epoch = int(epoch)
        self.landing_groups = frozenset(map(int, landing_groups))
        self.routes.clear()
        self.neighbor_routes.clear()
        self.changed_groups.clear()
        self.intent_hops.clear()
        self.feasible_distances.clear()
        self.validation_priority_groups.clear()
        for group in self.landing_groups:
            self.routes[group] = RouteEntry(
                self.epoch, group, 0.0, 0.0, (), 0, True, True,
                self.satellite, self.epoch,
            )
            self.feasible_distances[group] = 0.0
            self.changed_groups.add(group)

    def add_link(self, link: LocalLink) -> None:
        self.links[int(link.neighbor)] = link

    def remove_link(self, neighbor: int) -> set[int]:
        """删除本地失效链路并返回需要重算的目的组。"""
        neighbor = int(neighbor)
        self.links.pop(neighbor, None)
        affected = {group for sender, group in self.neighbor_routes if sender == neighbor}
        for key in [key for key in self.neighbor_routes if key[0] == neighbor]:
            self.neighbor_routes.pop(key, None)
        affected.update(
            group for group, route in self.routes.items() if neighbor in route.successors
        )
        return affected

    def receive(
        self, message: ControlMessage, current_round: int, entry_ttl: int,
        maximum_message_age: int | None,
        control_neighbors: frozenset[int] | None = None,
    ) -> set[int]:
        """接收一个邻居消息；返回需要重新计算的目的组。"""
        allowed = self.links if control_neighbors is None else control_neighbors
        if message.epoch != self.epoch or message.sender not in allowed:
            return set()
        age = int(current_round) - int(message.sent_round)
        if maximum_message_age is not None and age > int(maximum_message_age):
            return set()
        affected: set[int] = set()
        for item in message.entries:
            group = int(item.group)
            key = (int(message.sender), group)
            if math.isfinite(float(item.rank)):
                self.neighbor_routes[key] = AdvertisedRoute(
                    self.epoch, group, float(item.rank), int(message.sent_round),
                    int(current_round) + int(entry_ttl),
                    max(0, int(item.intent_hops_left) - 1),
                    bool(item.validated),
                    item.attachment, int(item.attachment_version),
                    tuple(map(int, item.successors)),
                )
                if item.intent_hops_left > 0:
                    self.intent_hops[group] = max(
                        self.intent_hops.get(group, 0),
                        max(0, int(item.intent_hops_left) - 1),
                    )
                if item.validated:
                    self.validation_priority_groups.add(group)
            else:
                self.neighbor_routes.pop(key, None)
            affected.add(group)
        return affected

    def expire(self, current_round: int) -> set[int]:
        """清除超过TTL的邻居状态，不把过期信息继续当作可达。"""
        expired = [
            key for key, item in self.neighbor_routes.items()
            if item.expires_round < int(current_round)
        ]
        for key in expired:
            self.neighbor_routes.pop(key, None)
        return {group for _neighbor, group in expired}

    def recompute(self, groups: set[int], current_round: int, epsilon: float) -> int:
        """仅利用本地链路和邻居公告更新路由。

        同一epoch内，新successor公告的rank必须严格小于本星历史feasible
        distance。计划拓扑变化通过新epoch重新收敛，避免链路失效后简单距离
        递增产生count-to-infinity和瞬时环路。
        """
        changes = 0
        for group in sorted(map(int, groups)):
            if group in self.landing_groups:
                continue
            old = self.routes.get(group)
            feasible_distance = self.feasible_distances.get(group, math.inf)
            rows: list[tuple[float, int, float, bool, int | None, int]] = []
            for neighbor, link in self.links.items():
                advertised = self.neighbor_routes.get((neighbor, group))
                if advertised is None or advertised.epoch != self.epoch:
                    continue
                if not advertised.validated and not advertised.rank + epsilon < feasible_distance:
                    if (
                        old is None or neighbor not in old.successors
                        or not advertised.rank + epsilon < old.rank
                    ):
                        continue
                rows.append((
                    link.structural_cost + advertised.rank, neighbor,
                    advertised.rank, advertised.validated,
                    advertised.attachment, advertised.attachment_version,
                ))
            if not rows:
                if old is not None:
                    self.routes.pop(group, None)
                    self.changed_groups.add(group)
                    changes += 1
                continue
            # 当前epoch由Landing逐跳签发的候选优先于继承的未验证候选。
            if any(row[3] for row in rows):
                rows = [row for row in rows if row[3]]
            # 等价距离时固定选择一个Landing attachment，避免把多个根的
            # successor混入同一条路由而失去依赖关系。
            best_row = min(rows, key=lambda row: (
                row[0], row[4] if row[4] is not None else 2**31, row[1]
            ))
            best, attachment, attachment_version = (
                best_row[0], best_row[4], best_row[5]
            )
            successors = tuple(sorted(
                neighbor
                for total, neighbor, neighbor_rank, _validated, root, version in rows
                if abs(total - best) <= epsilon
                and root == attachment and version == attachment_version
                and neighbor_rank + epsilon < best
            ))
            if not successors:
                if old is not None:
                    self.routes.pop(group, None)
                    self.changed_groups.add(group)
                    changes += 1
                continue
            new = RouteEntry(
                self.epoch, group, float(best), min(feasible_distance, float(best)),
                successors, int(current_round), False,
                any(validated for total, _neighbor, _rank, validated, root, version in rows
                    if abs(total - best) <= epsilon
                    and root == attachment and version == attachment_version),
                attachment, attachment_version,
            )
            semantic_change = (
                old is None
                or abs(old.rank - new.rank) > epsilon
                or abs(old.feasible_distance - new.feasible_distance) > epsilon
                or old.successors != new.successors
                or old.epoch != new.epoch
                or old.validated != new.validated
                or old.attachment != new.attachment
                or old.attachment_version != new.attachment_version
            )
            if semantic_change:
                self.routes[group] = new
                self.feasible_distances[group] = new.feasible_distance
                self.changed_groups.add(group)
                changes += 1
        return changes

    def state_bytes(self) -> int:
        """按协议字段估计状态量，不计Python对象固定开销。"""
        successor_bytes = 2 * sum(
            len(item.successors) for item in self.neighbor_routes.values()
        )
        return (
            8 * len(self.links) + 20 * len(self.routes)
            + 16 * len(self.neighbor_routes) + successor_bytes
        )
