"""Group-DV 控制面模拟器。

全局实验环境只负责投递点到点消息；距离更新逻辑全部在单星路由器内完成。
本模块没有Dijkstra、FlowTrace、all-pairs distance或全局负载入口。
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np

from .state import (
    AdvertisementEntry, ControlMessage, LocalLink, RouteEntry, SatelliteRouter,
)


@dataclass(frozen=True)
class GroupDVConfig:
    entry_ttl_rounds: int = 16
    maximum_message_age: int | None = 16
    message_delay_rounds: int = 0
    refresh_interval_rounds: int | None = None
    rank_epsilon: float = 1e-9
    # triggered：发送变化；periodic：仅按refresh周期发送完整本地表。
    update_mode: str = "triggered"
    per_node_entry_budget: int | None = None
    # 只依赖本地收到的validated公告，优先沿既有依赖树传播新epoch证书。
    prioritize_validation_frontier: bool = False
    # 默认关闭以保持原Group-DV口径；Bounded-Stretch显式开启。
    advertise_successors: bool = False


@dataclass(frozen=True)
class RoundStatistics:
    round_index: int
    messages: int
    entries: int
    bytes: int
    route_changes: int
    finite_routes: int
    pending_messages: int
    maximum_sender_bytes: int = 0
    maximum_link_bytes: int = 0
    maximum_receiver_entries: int = 0


@dataclass(frozen=True)
class TransitionStatistics:
    reused_routes: int
    invalidated_routes: int
    affected_satellites: int
    added_links: int
    removed_links: int
    retained_attachments: int = 0
    added_attachments: int = 0
    removed_attachments: int = 0


class GroupDVNetwork:
    """由相互独立的 ``SatelliteRouter`` 组成的消息传递环境。"""

    def __init__(self, routers: dict[int, SatelliteRouter],
                 landing_groups: Sequence[Sequence[int]], epoch: int,
                 config: GroupDVConfig | None = None,
                 intent_seeds: dict[int, dict[int, int]] | None = None) -> None:
        self.routers = routers
        self.landing_groups = tuple(frozenset(map(int, x)) for x in landing_groups)
        self.epoch = int(epoch)
        self.config = config or GroupDVConfig()
        self.intent_seeds = intent_seeds or {}
        self.current_round = 0
        self.pending: dict[int, list[ControlMessage]] = {}
        # 默认控制面与逻辑路由拓扑一致；Pre-Convergence可单独替换。
        self.control_neighbors: dict[int, frozenset[int]] = {
            satellite: frozenset(router.links) for satellite, router in routers.items()
        }
        self.control_delays: dict[tuple[int, int], float] = {
            (satellite, neighbor): link.propagation_delay_s
            for satellite, router in routers.items()
            for neighbor, link in router.links.items()
        }
        self.control_follows_logical = True
        self.history: list[RoundStatistics] = []
        self.total_messages = self.total_entries = self.total_bytes = 0
        self.attachment_versions: dict[tuple[int, int], int] = {}
        self.begin_epoch(self.epoch, preserve_pending=False)

    def install_intent_seeds(self, seeds: dict[int, dict[int, int]]) -> None:
        """安装由LHR动态链路端点携带的紧凑目的意图。"""
        self.intent_seeds = seeds
        for satellite, groups in seeds.items():
            router = self.routers.get(int(satellite))
            if router is None:
                continue
            for group, radius in groups.items():
                router.intent_hops[int(group)] = max(0, int(radius))
                if int(group) in router.routes:
                    router.changed_groups.add(int(group))

    def set_control_edges(
        self, edges: np.ndarray, delays: np.ndarray, *, follow_logical: bool = False
    ) -> None:
        """设置此刻真实可用于邻居公告的物理链路，不改变目标路由图。"""
        neighbors = {satellite: set() for satellite in self.routers}
        control_delays: dict[tuple[int, int], float] = {}
        for raw_edge, raw_delay in zip(
            np.asarray(edges, dtype=int), np.asarray(delays, dtype=float)
        ):
            first, second = map(int, raw_edge)
            if first not in neighbors or second not in neighbors:
                continue
            neighbors[first].add(second)
            neighbors[second].add(first)
            control_delays[(first, second)] = float(raw_delay)
            control_delays[(second, first)] = float(raw_delay)
        self.control_neighbors = {
            satellite: frozenset(values) for satellite, values in neighbors.items()
        }
        self.control_delays = control_delays
        self.control_follows_logical = bool(follow_logical)

    @classmethod
    def from_edges(cls, number_of_satellites: int, edges: np.ndarray,
                   delays: np.ndarray, landing_groups: Sequence[Sequence[int]],
                   epoch: int, config: GroupDVConfig | None = None) -> "GroupDVNetwork":
        """环境把物理边分发为本地链路；路由器本身看不到完整边集。"""
        routers = {
            sat: SatelliteRouter(satellite=sat, links={})
            for sat in range(1, int(number_of_satellites) + 1)
        }
        for raw_edge, raw_delay in zip(np.asarray(edges, dtype=int), np.asarray(delays, dtype=float)):
            first, second = map(int, raw_edge)
            delay = float(raw_delay)
            routers[first].add_link(LocalLink(second, delay))
            routers[second].add_link(LocalLink(first, delay))
        return cls(routers, landing_groups, epoch, config)

    def begin_epoch(self, epoch: int, *, preserve_pending: bool = True) -> None:
        """开始新拓扑版本；旧消息即使延迟到达也会因epoch不符被丢弃。"""
        self.epoch = int(epoch)
        self.current_round = 0
        self.history.clear()
        self.total_messages = self.total_entries = self.total_bytes = 0
        if not preserve_pending:
            self.pending.clear()
        groups_by_satellite = {satellite: set() for satellite in self.routers}
        for group, landings in enumerate(self.landing_groups):
            for satellite in landings:
                if satellite in groups_by_satellite:
                    groups_by_satellite[satellite].add(group)
        for satellite, router in self.routers.items():
            router.begin_epoch(self.epoch, frozenset(groups_by_satellite[satellite]))
        self.attachment_versions = {
            (group, satellite): self.epoch
            for group, landings in enumerate(self.landing_groups)
            for satellite in landings
        }
        self.install_intent_seeds(self.intent_seeds)

    def transition_epoch(
        self, edges: np.ndarray, delays: np.ndarray,
        landing_groups: Sequence[Sequence[int]], epoch: int,
        *, intent_seeds: dict[int, dict[int, int]] | None = None,
    ) -> TransitionStatistics:
        """在新版本中保留可局部复用的状态，并撤销直接失效依赖。

        继承条目仍须经过数据面的严格rank下降检查。断链端点立即撤销依赖
        该后继的条目；撤销再通过普通邻居消息向上游扩散。新增链路的两个
        端点会公告现有路由，使shortcut无需从Landing重新传播到端点。
        """
        old_epoch = self.epoch
        old_links = {
            satellite: set(router.links) for satellite, router in self.routers.items()
        }
        new_links = {satellite: {} for satellite in self.routers}
        for raw_edge, raw_delay in zip(np.asarray(edges, dtype=int), np.asarray(delays, dtype=float)):
            first, second = map(int, raw_edge)
            delay = float(raw_delay)
            new_links[first][second] = LocalLink(second, delay)
            new_links[second][first] = LocalLink(first, delay)

        new_landings = tuple(frozenset(map(int, values)) for values in landing_groups)
        changed_landing_groups = {
            group for group, (old, new) in enumerate(
                zip(self.landing_groups, new_landings)
            ) if old != new
        }
        groups_by_satellite = {satellite: set() for satellite in self.routers}
        for group, satellites in enumerate(new_landings):
            for satellite in satellites:
                if satellite in groups_by_satellite:
                    groups_by_satellite[satellite].add(group)

        self.epoch = int(epoch)
        self.landing_groups = new_landings
        self.current_round = 0
        self.history.clear()
        self.total_messages = self.total_entries = self.total_bytes = 0
        # 保留途中旧消息，用epoch检查自然拒绝。
        reused = invalidated = affected_satellites = added_count = removed_count = 0
        for satellite, router in self.routers.items():
            previous_links = old_links[satellite]
            current_links = set(new_links[satellite])
            added = current_links - previous_links
            removed = previous_links - current_links
            added_count += len(added)
            removed_count += len(removed)
            old_landing = router.landing_groups
            router.epoch = self.epoch
            router.links = new_links[satellite]
            router.landing_groups = frozenset(groups_by_satellite[satellite])
            router.changed_groups.clear()
            router.intent_hops.clear()
            router.validation_priority_groups.clear()

            # 旧邻居公告只在物理邻接仍存在时保留，并换成新shadow版本。
            router.neighbor_routes = {
                (neighbor, group): item.__class__(
                    self.epoch, group, item.rank, item.sent_round,
                    item.expires_round, item.intent_hops_left, False,
                    item.attachment, item.attachment_version,
                )
                for (neighbor, group), item in router.neighbor_routes.items()
                if neighbor in current_links and group not in changed_landing_groups
            }
            old_routes = dict(router.routes)
            router.routes.clear()
            for group, route in old_routes.items():
                # Landing集合改变等价于目的根版本改变。旧距离不可与新根拼接，
                # 因而对该目的组执行局部冷重置，避免count-to-infinity。
                if group in changed_landing_groups:
                    router.feasible_distances.pop(group, None)
                    router.changed_groups.add(group)
                    invalidated += 1
                    continue
                if group in router.landing_groups:
                    router.routes[group] = route.__class__(
                        self.epoch, group, 0.0, 0.0, (), 0, True, True
                        , satellite, self.epoch
                    )
                    router.feasible_distances[group] = 0.0
                    reused += 1
                    continue
                successors = tuple(x for x in route.successors if x in current_links)
                if successors and group not in old_landing:
                    router.routes[group] = route.__class__(
                        self.epoch, group, route.rank, route.feasible_distance,
                        successors, 0, False, False,
                        route.attachment, route.attachment_version,
                    )
                    router.feasible_distances[group] = route.feasible_distance
                    reused += 1
                else:
                    router.changed_groups.add(group)
                    invalidated += 1
            # 新Landing必须立即发布；取消Landing必须撤销旧的零距离。
            landing_change = old_landing ^ router.landing_groups
            for group in router.landing_groups:
                if group not in router.routes:
                    router.routes[group] = RouteEntry(
                        self.epoch, group, 0.0, 0.0, (), 0, True, True,
                        satellite, self.epoch,
                    )
                    router.feasible_distances[group] = 0.0
                # 每个新epoch至少由合法Landing签发一次根公告，保证撤销扩散后
                # 仍能从可信根重新学习距离增加后的路径。
                router.changed_groups.add(group)
            router.changed_groups.update(landing_change)
            # 新链路端点需要交换现有表；否则shortcut无法被发现。
            if added:
                router.changed_groups.update(router.routes)
            # 继承条目在新epoch中必须至少向邻居重新签发一次。这样撤销传播
            # 不会被“语义未变化”的旧条目截断，同时仍省去从Landing逐跳冷启动。
            router.changed_groups.update(router.routes)
            if added or removed or landing_change or router.changed_groups:
                affected_satellites += 1

        self.intent_seeds = intent_seeds or {}
        self.install_intent_seeds(self.intent_seeds)
        if self.control_follows_logical:
            self.set_control_edges(edges, delays, follow_logical=True)
        return TransitionStatistics(
            reused, invalidated, affected_satellites,
            added_count // 2, removed_count // 2,
        )

    def transition_epoch_incremental(
        self, edges: np.ndarray, delays: np.ndarray,
        landing_groups: Sequence[Sequence[int]], epoch: int,
        *, intent_seeds: dict[int, dict[int, int]] | None = None,
    ) -> TransitionStatistics:
        """稳定目的组下的增量Landing维护。

        目的组ID不变；每条路由显式记录其Landing attachment。跨时隙只
        保留attachment仍存在且本地后继链路仍在的结构状态，但将其标为
        未验证。合法Landing在新拓扑版本签发证书，证书沿严格下降的旧依赖
        链逐跳传播；数据面在验证完成前不会使用该条目。因此这里复用的是
        路由依赖与传播优先级，而不是盲目信任旧距离。
        """
        old_links = {
            satellite: set(router.links) for satellite, router in self.routers.items()
        }
        old_landings = self.landing_groups
        old_versions = dict(self.attachment_versions)
        new_landings = tuple(frozenset(map(int, values)) for values in landing_groups)
        new_links = {satellite: {} for satellite in self.routers}
        for raw_edge, raw_delay in zip(np.asarray(edges, dtype=int), np.asarray(delays, dtype=float)):
            first, second = map(int, raw_edge)
            link_first = LocalLink(second, float(raw_delay))
            link_second = LocalLink(first, float(raw_delay))
            new_links[first][second] = link_first
            new_links[second][first] = link_second

        retained = added_attachments = removed_attachments = 0
        versions: dict[tuple[int, int], int] = {}
        for group, (before, after) in enumerate(zip(old_landings, new_landings)):
            for landing in before & after:
                versions[(group, landing)] = old_versions.get((group, landing), self.epoch)
                retained += 1
            for landing in after - before:
                versions[(group, landing)] = int(epoch)
                added_attachments += 1
            removed_attachments += len(before - after)

        groups_by_satellite = {satellite: set() for satellite in self.routers}
        for group, landings in enumerate(new_landings):
            for satellite in landings:
                if satellite in groups_by_satellite:
                    groups_by_satellite[satellite].add(group)

        self.epoch = int(epoch)
        self.landing_groups = new_landings
        self.attachment_versions = versions
        self.current_round = 0
        self.history.clear()
        self.total_messages = self.total_entries = self.total_bytes = 0
        reused = invalidated = affected = added_links = removed_links = 0

        for satellite, router in self.routers.items():
            previous_neighbors = old_links[satellite]
            current_neighbors = set(new_links[satellite])
            added = current_neighbors - previous_neighbors
            removed = previous_neighbors - current_neighbors
            added_links += len(added)
            removed_links += len(removed)
            router.epoch = self.epoch
            router.links = new_links[satellite]
            router.landing_groups = frozenset(groups_by_satellite[satellite])
            router.changed_groups.clear()
            router.intent_hops.clear()
            router.validation_priority_groups.clear()

            # 邻居公告可作为依赖骨架保留，但必须在新epoch重新验证。
            router.neighbor_routes = {
                (neighbor, group): item.__class__(
                    self.epoch, group, item.rank, 0,
                    self.config.entry_ttl_rounds, item.intent_hops_left, False,
                    item.attachment, item.attachment_version,
                )
                for (neighbor, group), item in router.neighbor_routes.items()
                if neighbor in current_neighbors
            }

            old_routes = dict(router.routes)
            router.routes.clear()
            router.feasible_distances.clear()
            for group, route in old_routes.items():
                root = route.attachment
                successors = tuple(x for x in route.successors if x in current_neighbors)
                keep = (
                    root is not None
                    and not route.is_landing
                    and bool(successors)
                )
                if keep and group not in router.landing_groups:
                    router.routes[group] = route.__class__(
                        self.epoch, group, route.rank, route.feasible_distance,
                        successors, 0, False, False, root, route.attachment_version,
                    )
                    router.feasible_distances[group] = route.feasible_distance
                    router.changed_groups.add(group)
                    reused += 1
                else:
                    invalidated += 1
                    router.changed_groups.add(group)

            # 当前合法Landing是唯一能签发validated根证书的节点。
            for group in router.landing_groups:
                version = versions[(group, satellite)]
                router.routes[group] = RouteEntry(
                    self.epoch, group, 0.0, 0.0, (), 0, True, True,
                    satellite, version,
                )
                router.feasible_distances[group] = 0.0
                router.changed_groups.add(group)
                router.validation_priority_groups.add(group)
            if added:
                router.changed_groups.update(router.routes)
            if added or removed or router.changed_groups:
                affected += 1

        self.intent_seeds = intent_seeds or {}
        self.install_intent_seeds(self.intent_seeds)
        if self.control_follows_logical:
            self.set_control_edges(edges, delays, follow_logical=True)
        return TransitionStatistics(
            reused, invalidated, affected, added_links // 2, removed_links // 2,
            retained, added_attachments, removed_attachments,
        )

    def _outgoing_messages(self, round_index: int) -> list[ControlMessage]:
        refresh = self.config.refresh_interval_rounds
        messages: list[ControlMessage] = []
        for router in self.routers.values():
            mode = self.config.update_mode
            groups = set(router.changed_groups) if mode != "periodic" else set()
            if refresh and round_index % int(refresh) == 0:
                groups.update(router.routes)
            if not groups:
                continue
            ordered = sorted(
                groups,
                key=lambda group: (
                    -int(
                        self.config.prioritize_validation_frontier
                        and group in router.validation_priority_groups
                    ),
                    -router.intent_hops.get(group, 0),
                    group,
                ),
            )
            budget = self.config.per_node_entry_budget
            selected = ordered if budget is None else ordered[:max(0, int(budget))]
            if not selected:
                continue
            entries = tuple(AdvertisementEntry(
                group,
                router.routes[group].rank if group in router.routes else math.inf,
                router.intent_hops.get(group, 0),
                router.routes[group].validated if group in router.routes else True,
                router.routes[group].attachment if group in router.routes else None,
                router.routes[group].attachment_version if group in router.routes else -1,
                (
                    router.routes[group].successors
                    if self.config.advertise_successors and group in router.routes
                    else ()
                ),
            ) for group in selected)
            for neighbor in sorted(self.control_neighbors.get(router.satellite, ())):
                messages.append(ControlMessage(
                    router.satellite, neighbor, self.epoch, round_index, entries
                ))
            router.changed_groups.difference_update(selected)
            router.validation_priority_groups.difference_update(selected)
        return messages

    def step(self) -> RoundStatistics:
        self.current_round += 1
        round_index = self.current_round
        outgoing = self._outgoing_messages(round_index)
        delay = max(0, int(self.config.message_delay_rounds))
        for message in outgoing:
            self.pending.setdefault(round_index + delay, []).append(message)
        incoming = self.pending.pop(round_index, [])
        affected = {satellite: set() for satellite in self.routers}
        for message in incoming:
            affected[message.receiver].update(self.routers[message.receiver].receive(
                message, round_index, self.config.entry_ttl_rounds,
                self.config.maximum_message_age,
                self.control_neighbors.get(message.receiver, frozenset()),
            ))
        for satellite, router in self.routers.items():
            affected[satellite].update(router.expire(round_index))
        route_changes = sum(
            self.routers[satellite].recompute(groups, round_index, self.config.rank_epsilon)
            for satellite, groups in affected.items() if groups
        )
        message_count = len(outgoing)
        entry_count = sum(len(message.entries) for message in outgoing)
        byte_count = sum(message.byte_size for message in outgoing)
        sender_bytes: dict[int, int] = {}
        link_bytes: dict[tuple[int, int], int] = {}
        receiver_entries: dict[int, int] = {}
        for message in outgoing:
            sender_bytes[message.sender] = (
                sender_bytes.get(message.sender, 0) + message.byte_size
            )
            link_bytes[(message.sender, message.receiver)] = (
                link_bytes.get((message.sender, message.receiver), 0)
                + message.byte_size
            )
            receiver_entries[message.receiver] = (
                receiver_entries.get(message.receiver, 0) + len(message.entries)
            )
        self.total_messages += message_count
        self.total_entries += entry_count
        self.total_bytes += byte_count
        row = RoundStatistics(
            round_index, message_count, entry_count, byte_count, route_changes,
            sum(len(router.routes) for router in self.routers.values()),
            sum(len(values) for values in self.pending.values()),
            max(sender_bytes.values(), default=0),
            max(link_bytes.values(), default=0),
            max(receiver_entries.values(), default=0),
        )
        self.history.append(row)
        return row

    def run_rounds(self, rounds: int) -> tuple[RoundStatistics, ...]:
        return tuple(self.step() for _ in range(max(0, int(rounds))))

    def run_until_converged(self, maximum_rounds: int = 256) -> int:
        for _ in range(max(1, int(maximum_rounds))):
            row = self.step()
            changed = any(router.changed_groups for router in self.routers.values())
            if row.route_changes == 0 and not changed and not self.pending:
                return row.round_index
        raise RuntimeError(f"Group-DV在{maximum_rounds}轮内没有收敛")

    def remove_link(self, first: int, second: int) -> None:
        """模拟意外链路失效；端点立即感知，其余节点等待撤销公告。"""
        first, second = int(first), int(second)
        for node, neighbor in ((first, second), (second, first)):
            affected = self.routers[node].remove_link(neighbor)
            self.routers[node].recompute(affected, self.current_round, self.config.rank_epsilon)

    def average_state_bytes(self) -> float:
        return float(np.mean([router.state_bytes() for router in self.routers.values()]))

    def maximum_state_bytes(self) -> int:
        return max((router.state_bytes() for router in self.routers.values()), default=0)

    def finite_route_fraction(self) -> float:
        denominator = max(len(self.routers) * len(self.landing_groups), 1)
        return sum(len(router.routes) for router in self.routers.values()) / denominator

    def route_table_snapshot(self) -> dict[int, dict[int, float]]:
        """仅供离线诊断；在线转发不会读取该全局快照。"""
        return {
            satellite: {group: route.rank for group, route in router.routes.items()}
            for satellite, router in self.routers.items()
        }
