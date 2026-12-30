"""目的组下游压力的邻居传播。

本模块只接收每颗卫星对本地出链路的测量和邻居公告。它不接受全局负载表、
Dijkstra路径或FlowTrace。压力只用于已验证的严格下降后继之间排序，不改变
Group-DV提供的无环结构。
"""

from __future__ import annotations

from dataclasses import dataclass
import math

from .protocol import GroupDVNetwork


@dataclass(frozen=True)
class PressureConfig:
    gamma: float = 0.85
    ewma_alpha: float = 0.5
    quantum: float = 0.02
    entry_ttl_rounds: int = 8
    refresh_interval_rounds: int = 4
    change_epsilon: float = 1e-9


@dataclass(frozen=True)
class PressureRoundStatistics:
    round_index: int
    messages: int
    entries: int
    bytes: int
    changes: int


class DownstreamPressureNetwork:
    """在固定Group-DV DAG上维护量化的目的组压力。"""

    def __init__(self, structural: GroupDVNetwork,
                 config: PressureConfig | None = None) -> None:
        self.structural = structural
        self.config = config or PressureConfig()
        self.round_index = 0
        self.local_prices: dict[int, dict[int, float]] = {}
        self.landing_prices: dict[tuple[int, int], float] = {}
        self.values: dict[tuple[int, int], float] = {}
        self.neighbor_values: dict[tuple[int, int, int], tuple[float, int]] = {}
        self.changed: set[tuple[int, int]] = set()
        self.history: list[PressureRoundStatistics] = []
        self.total_messages = self.total_entries = self.total_bytes = 0
        self._initialize_roots()

    def _initialize_roots(self) -> None:
        for satellite, router in self.structural.routers.items():
            for group in router.landing_groups:
                key = (satellite, group)
                self.values[key] = float(self.landing_prices.get(key, 0.0))
                self.changed.add(key)

    def set_measurements(
        self, local_prices: dict[int, dict[int, float]],
        landing_prices: dict[tuple[int, int], float] | None = None,
    ) -> None:
        """安装本地测量；调用者只能向每颗卫星提供其自身资源状态。"""
        updated_local = {
            int(node): {int(neighbor): max(0.0, float(value))
                        for neighbor, value in values.items()}
            for node, values in local_prices.items()
        }
        changed_nodes = {
            node for node in set(self.local_prices) | set(updated_local)
            if self.local_prices.get(node) != updated_local.get(node)
        }
        self.local_prices = updated_local
        changed_landings: set[tuple[int, int]] = set()
        if landing_prices is not None:
            updated_landings = {
                (int(node), int(group)): max(0.0, float(value))
                for (node, group), value in landing_prices.items()
            }
            changed_landings = {
                key for key in set(self.landing_prices) | set(updated_landings)
                if self.landing_prices.get(key) != updated_landings.get(key)
            }
            self.landing_prices = updated_landings
        for satellite, router in self.structural.routers.items():
            if satellite not in changed_nodes:
                continue
            for group, route in router.routes.items():
                if route.validated:
                    self.changed.add((satellite, group))
        self.changed.update(changed_landings)

    def _quantize(self, value: float) -> float:
        quantum = max(float(self.config.quantum), 1e-12)
        return round(max(0.0, float(value)) / quantum) * quantum

    def step(self) -> PressureRoundStatistics:
        self.round_index += 1
        refresh = self.config.refresh_interval_rounds
        outgoing = set(self.changed)
        if refresh and self.round_index % int(refresh) == 0:
            outgoing.update(self.values)

        entries = 0
        used_links: set[tuple[int, int]] = set()
        for satellite, group in sorted(outgoing):
            value = self.values.get((satellite, group), math.inf)
            if not math.isfinite(value):
                continue
            for neighbor in self.structural.control_neighbors.get(satellite, ()):
                self.neighbor_values[(neighbor, satellite, group)] = (
                    value, self.round_index + int(self.config.entry_ttl_rounds)
                )
                used_links.add((satellite, neighbor))
                entries += 1
        # 同一轮、同一邻居的多个目的项合并到一个控制包，摊薄固定包头。
        messages = len(used_links)
        byte_count = messages * 12 + entries * 12
        self.changed.difference_update(outgoing)

        expired = [key for key, (_value, ttl) in self.neighbor_values.items()
                   if ttl < self.round_index]
        for key in expired:
            self.neighbor_values.pop(key, None)

        changes = 0
        # rank严格下降，因此同步松弛不会制造压力引导的转发环。
        for satellite, router in self.structural.routers.items():
            for group, route in router.routes.items():
                if not route.validated:
                    continue
                key = (satellite, group)
                if route.is_landing:
                    raw = float(self.landing_prices.get(key, 0.0))
                else:
                    candidates = []
                    for neighbor in route.successors:
                        item = self.neighbor_values.get((satellite, neighbor, group))
                        if item is None:
                            continue
                        local = self.local_prices.get(satellite, {}).get(neighbor, 0.0)
                        candidates.append(max(float(local), self.config.gamma * item[0]))
                    if not candidates:
                        continue
                    raw = min(candidates)
                old = self.values.get(key)
                smooth = raw if old is None else (
                    self.config.ewma_alpha * raw
                    + (1.0 - self.config.ewma_alpha) * old
                )
                value = self._quantize(smooth)
                if old is None or abs(old - value) > self.config.change_epsilon:
                    self.values[key] = value
                    self.changed.add(key)
                    changes += 1

        row = PressureRoundStatistics(
            self.round_index, messages, entries, byte_count, changes
        )
        self.history.append(row)
        self.total_messages += messages
        self.total_entries += entries
        self.total_bytes += byte_count
        return row

    def run_until_converged(self, maximum_rounds: int = 64) -> int:
        for _ in range(max(1, int(maximum_rounds))):
            row = self.step()
            if row.changes == 0 and not self.changed:
                return self.round_index
        return self.round_index

    def destination_neighbor_prices(
        self, mode: str = "combined", *, include_bounded_neighbors: bool = False
    ) -> dict[tuple[int, int], dict[int, float]]:
        """导出本星可见的后继排序价格，不暴露全局压力表。"""
        if mode not in {"local", "downstream", "combined"}:
            raise ValueError(f"未知压力模式: {mode}")
        result: dict[tuple[int, int], dict[int, float]] = {}
        for satellite, router in self.structural.routers.items():
            for group, route in router.routes.items():
                if not route.validated or route.is_landing:
                    continue
                prices = {}
                neighbors = router.links if include_bounded_neighbors else route.successors
                for neighbor in neighbors:
                    local = self.local_prices.get(satellite, {}).get(neighbor, 0.0)
                    advertised = self.neighbor_values.get((satellite, neighbor, group))
                    downstream = (
                        self.config.gamma * advertised[0]
                        if advertised is not None else math.inf
                    )
                    if mode == "local":
                        prices[neighbor] = float(local)
                    elif mode == "downstream":
                        prices[neighbor] = float(downstream)
                    else:
                        prices[neighbor] = max(float(local), float(downstream))
                if prices:
                    result[(satellite, group)] = prices
        return result
