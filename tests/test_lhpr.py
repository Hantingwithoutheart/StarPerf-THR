"""LHPR Stage A 的信息传播、版本和无环性测试。"""

from __future__ import annotations

import math
import unittest
from dataclasses import replace

import numpy as np

from src.XML_constellation.topology_pipeline.resilient.lhpr import (
    DownstreamPressureNetwork,
    GroupDVConfig,
    GroupDVNetwork,
    PressureConfig,
    forward_bounded_stretch,
    forward_single_path,
)
from src.XML_constellation.topology_pipeline.resilient.lhpr.state import (
    AdvertisementEntry,
    ControlMessage,
    RouteEntry,
)


def network(edges, landings=((4,),), *, epoch=7, delay=0, maximum_age=16, ttl=16):
    array = np.asarray(edges, dtype=np.int16).reshape(-1, 2)
    return GroupDVNetwork.from_edges(
        4,
        array,
        np.full(len(array), 0.001, dtype=float),
        landings,
        epoch,
        GroupDVConfig(
            entry_ttl_rounds=ttl,
            message_delay_rounds=delay,
            maximum_message_age=maximum_age,
        ),
    )


class GroupDVTests(unittest.TestCase):
    def test_one_round_propagates_exactly_one_hop(self):
        dv = network(((1, 2), (2, 3), (3, 4)))
        dv.run_rounds(1)
        self.assertEqual(dv.routers[3].routes[0].rank, 1.0)
        self.assertNotIn(0, dv.routers[2].routes)
        dv.run_rounds(2)
        self.assertEqual(dv.routers[1].routes[0].rank, 3.0)

    def test_converged_distance_uses_shortcut(self):
        dv = network(((1, 2), (2, 3), (3, 4), (1, 4)))
        rounds = dv.run_until_converged()
        result = forward_single_path(dv.routers, 1, 0, dv.epoch)
        self.assertLessEqual(rounds, 3)
        self.assertTrue(result.reached)
        self.assertEqual(result.path, (1, 4))

    def test_anycast_selects_nearest_legal_landing(self):
        dv = network(((1, 2), (2, 3), (3, 4)), landings=((1, 4),))
        dv.run_until_converged()
        self.assertEqual(forward_single_path(dv.routers, 2, 0, 7).path, (2, 1))
        self.assertEqual(forward_single_path(dv.routers, 3, 0, 7).path, (3, 4))

    def test_delayed_old_epoch_message_is_ignored(self):
        dv = network(((1, 2), (2, 3), (3, 4)), delay=2)
        dv.run_rounds(1)  # epoch 7 的消息仍在途中
        dv.begin_epoch(8, preserve_pending=True)
        dv.run_rounds(2)  # 旧消息到达，但不得污染epoch 8
        self.assertTrue(all(
            route.epoch == 8
            for router in dv.routers.values() for route in router.routes.values()
        ))

    def test_message_older_than_age_limit_is_rejected(self):
        dv = network(((1, 2), (2, 3), (3, 4)), delay=2, maximum_age=1)
        dv.run_rounds(4)
        self.assertNotIn(0, dv.routers[3].routes)

    def test_expired_neighbor_state_is_withdrawn(self):
        dv = network(((1, 2), (2, 3), (3, 4)), ttl=1)
        dv.run_rounds(3)
        self.assertIn(0, dv.routers[1].routes)
        dv.run_rounds(3)
        result = forward_single_path(dv.routers, 1, 0, dv.epoch)
        self.assertFalse(result.looped)
        self.assertFalse(result.reached)

    def test_stale_successors_fail_safely_without_loop(self):
        dv = network(((1, 2), (2, 3), (3, 4), (1, 3)))
        dv.run_until_converged()
        dv.remove_link(1, 3)
        result = forward_single_path(dv.routers, 1, 0, dv.epoch)
        self.assertFalse(result.looped)
        self.assertIn(result.reason, {"reached", "no_route", "stale_rank", "no_feasible_successor"})

    def test_packet_rank_guard_rejects_asynchronous_two_node_cycle(self):
        dv = network(((1, 2), (2, 3), (3, 4)))
        dv.run_until_converged()
        # 人工构造异步错误FIB：版本相同但两个节点互指。严格rank检查必须阻断。
        dv.routers[1].routes[0] = RouteEntry(7, 0, 2.0, 2.0, (2,), 9)
        dv.routers[2].routes[0] = RouteEntry(7, 0, 2.0, 2.0, (1,), 9)
        dv.routers[1].neighbor_routes[(2, 0)] = dv.routers[1].neighbor_routes[(2, 0)].__class__(
            7, 0, 1.0, 9, 20
        )
        dv.routers[2].neighbor_routes[(1, 0)] = dv.routers[2].neighbor_routes[(1, 0)].__class__(
            7, 0, 1.0, 9, 20
        )
        result = forward_single_path(dv.routers, 1, 0, 7)
        self.assertFalse(result.looped)
        self.assertEqual(result.reason, "stale_rank")

    def test_control_accounting_and_state_bytes(self):
        dv = network(((1, 2), (2, 3), (3, 4)))
        dv.run_until_converged()
        self.assertGreater(dv.total_messages, 0)
        self.assertGreater(dv.total_entries, 0)
        self.assertGreater(dv.total_bytes, 0)
        self.assertGreater(dv.average_state_bytes(), 0)
        self.assertLessEqual(dv.finite_route_fraction(), 1.0)

    def test_intent_entry_is_sent_first_under_budget(self):
        dv = GroupDVNetwork.from_edges(
            4,
            np.asarray(((1, 2), (2, 3), (3, 4)), dtype=np.int16),
            np.full(3, 0.001),
            ((4,), (4,)),
            7,
            GroupDVConfig(per_node_entry_budget=1),
        )
        dv.install_intent_seeds({4: {1: 4}})
        messages = dv._outgoing_messages(1)
        sent_by_landing = [m for m in messages if m.sender == 4]
        self.assertTrue(sent_by_landing)
        self.assertTrue(all(m.entries[0].group == 1 for m in sent_by_landing))

    def test_periodic_mode_waits_for_refresh(self):
        dv = GroupDVNetwork.from_edges(
            4,
            np.asarray(((1, 2), (2, 3), (3, 4)), dtype=np.int16),
            np.full(3, 0.001),
            ((4,),),
            7,
            GroupDVConfig(update_mode="periodic", refresh_interval_rounds=2),
        )
        self.assertEqual(dv.step().messages, 0)
        self.assertGreater(dv.step().messages, 0)

    def test_local_price_only_selects_among_safe_successors(self):
        dv = network(((1, 2), (2, 4), (1, 3), (3, 4)))
        dv.run_until_converged()
        result = forward_single_path(
            dv.routers, 1, 0, dv.epoch,
            local_link_prices={1: {2: 10.0, 3: 0.1}},
        )
        self.assertEqual(result.path, (1, 3, 4))
        self.assertTrue(result.reached)

    def test_warm_transition_reuses_unchanged_routes_and_finds_shortcut(self):
        dv = network(((1, 2), (2, 3), (3, 4)))
        dv.run_until_converged()
        stats = dv.transition_epoch(
            np.asarray(((1, 2), (2, 3), (3, 4), (1, 4)), dtype=np.int16),
            np.full(4, 0.001), ((4,),), 8,
        )
        self.assertGreater(stats.reused_routes, 0)
        self.assertEqual(stats.added_links, 1)
        dv.run_until_converged()
        self.assertEqual(forward_single_path(dv.routers, 1, 0, 8).path, (1, 4))

    def test_warm_transition_withdraws_removed_successor(self):
        dv = network(((1, 2), (2, 4), (1, 3), (3, 4)))
        dv.run_until_converged()
        dv.transition_epoch(
            np.asarray(((1, 2), (1, 3), (3, 4)), dtype=np.int16),
            np.full(3, 0.001), ((4,),), 8,
        )
        # 旧路径即使尚未完全修复，也不能穿过已删除的2-4。
        zero_round = forward_single_path(dv.routers, 2, 0, 8)
        self.assertFalse(zero_round.looped)
        self.assertNotIn((2, 4), tuple(zip(zero_round.path, zero_round.path[1:])))
        dv.run_until_converged()
        self.assertEqual(forward_single_path(dv.routers, 2, 0, 8).path, (2, 1, 3, 4))

    def test_warm_transition_revokes_old_landing(self):
        dv = network(((1, 2), (2, 3), (3, 4)), landings=((1, 4),))
        dv.run_until_converged()
        dv.transition_epoch(
            np.asarray(((1, 2), (2, 3), (3, 4)), dtype=np.int16),
            np.full(3, 0.001), ((4,),), 8,
        )
        self.assertNotIn(0, dv.routers[1].landing_groups)
        self.assertFalse(forward_single_path(dv.routers, 1, 0, 8).reached)
        dv.run_until_converged()
        self.assertEqual(forward_single_path(dv.routers, 1, 0, 8).path, (1, 2, 3, 4))

    def test_warm_one_replace_converges_without_loop(self):
        dv = network(((1, 2), (2, 3), (3, 4)))
        dv.run_until_converged()
        dv.transition_epoch(
            np.asarray(((1, 2), (2, 4), (3, 4)), dtype=np.int16),
            np.full(3, 0.001), ((4,),), 8,
        )
        dv.run_until_converged()
        result = forward_single_path(dv.routers, 1, 0, 8)
        self.assertTrue(result.reached)
        self.assertFalse(result.looped)
        self.assertEqual(result.path, (1, 2, 4))

    def test_warm_transition_rejects_delayed_previous_epoch(self):
        dv = network(((1, 2), (2, 3), (3, 4)), delay=2)
        dv.run_rounds(1)
        dv.transition_epoch(
            np.asarray(((1, 2), (2, 3), (3, 4)), dtype=np.int16),
            np.full(3, 0.001), ((4,),), 8,
        )
        dv.run_rounds(2)
        self.assertTrue(all(
            item.epoch == 8
            for router in dv.routers.values()
            for item in router.neighbor_routes.values()
        ))

    def test_warm_satellite_isolation_fails_safely(self):
        dv = network(((1, 2), (2, 3), (3, 4)))
        dv.run_until_converged()
        dv.transition_epoch(
            np.asarray(((1, 2), (3, 4)), dtype=np.int16),
            np.full(2, 0.001), ((4,),), 8,
        )
        result = forward_single_path(dv.routers, 1, 0, 8)
        self.assertFalse(result.looped)
        dv.run_until_converged()
        self.assertFalse(forward_single_path(dv.routers, 1, 0, 8).reached)

    def test_incremental_landing_keeps_surviving_attachment_dependency(self):
        dv = network(((1, 2), (2, 3), (3, 4)), landings=((1, 4),))
        dv.run_until_converged()
        # 节点3原来选择Landing 4；Landing集合删1加2不应清空这条依赖。
        self.assertEqual(dv.routers[3].routes[0].attachment, 4)
        stats = dv.transition_epoch_incremental(
            np.asarray(((1, 2), (2, 3), (3, 4)), dtype=np.int16),
            np.full(3, 0.001), ((2, 4),), 8,
        )
        self.assertGreater(stats.reused_routes, 0)
        self.assertEqual(dv.routers[3].routes[0].attachment, 4)
        # 新epoch证书尚未到达时，严格数据面拒绝未验证旧路径。
        self.assertEqual(
            forward_single_path(
                dv.routers, 3, 0, 8, require_validated=True
            ).reason,
            "unvalidated_route",
        )
        dv.run_until_converged()
        repaired = forward_single_path(
            dv.routers, 3, 0, 8, require_validated=True
        )
        self.assertTrue(repaired.reached)
        self.assertIn(repaired.path[-1], {2, 4})

    def test_incremental_landing_does_not_reuse_removed_attachment(self):
        dv = network(((1, 2), (2, 3), (3, 4)), landings=((1, 4),))
        dv.run_until_converged()
        self.assertEqual(dv.routers[3].routes[0].attachment, 4)
        dv.transition_epoch_incremental(
            np.asarray(((1, 2), (2, 3), (3, 4)), dtype=np.int16),
            np.full(3, 0.001), ((1,),), 8,
        )
        self.assertFalse(dv.routers[3].routes[0].validated)
        self.assertFalse(forward_single_path(
            dv.routers, 3, 0, 8, require_validated=True
        ).reached)
        dv.run_until_converged()
        result = forward_single_path(
            dv.routers, 3, 0, 8, require_validated=True
        )
        self.assertTrue(result.reached)
        self.assertEqual(result.path, (3, 2, 1))

    def test_incremental_removed_link_cannot_be_forwarded(self):
        dv = network(((1, 2), (2, 3), (3, 4)))
        dv.run_until_converged()
        dv.transition_epoch_incremental(
            np.asarray(((1, 2), (3, 4)), dtype=np.int16),
            np.full(2, 0.001), ((4,),), 8,
        )
        result = forward_single_path(
            dv.routers, 1, 0, 8, require_validated=True
        )
        self.assertFalse(result.reached)
        self.assertFalse(result.looped)

    def test_incremental_transition_rejects_delayed_old_certificate(self):
        dv = network(((1, 2), (2, 3), (3, 4)), delay=2)
        dv.run_rounds(1)  # epoch 7的根证书仍在途中
        dv.transition_epoch_incremental(
            np.asarray(((1, 2), (2, 3), (3, 4)), dtype=np.int16),
            np.full(3, 0.001), ((4,),), 8,
        )
        dv.run_rounds(2)
        self.assertTrue(all(
            item.epoch == 8
            for router in dv.routers.values()
            for item in router.neighbor_routes.values()
        ))
        self.assertFalse(forward_single_path(
            dv.routers, 1, 0, 8, require_validated=True
        ).looped)

    def test_shadow_route_cannot_use_future_link_for_control(self):
        # 目标逻辑图已有1-4，但预收敛期间物理控制图尚未建立该链路。
        dv = network(((1, 2), (2, 3), (3, 4), (1, 4)))
        control_edges = np.asarray(((1, 2), (2, 3), (3, 4)), dtype=np.int16)
        dv.set_control_edges(control_edges, np.full(3, 0.001))
        dv.run_until_converged()
        self.assertEqual(forward_single_path(dv.routers, 1, 0, 7).path, (1, 2, 3, 4))
        dv.set_control_edges(
            np.asarray(((1, 2), (2, 3), (3, 4), (1, 4)), dtype=np.int16),
            np.full(4, 0.001),
        )
        # 新链路建立后端点触发一次已有表交换，才能发现shortcut。
        dv.routers[1].changed_groups.update(dv.routers[1].routes)
        dv.routers[4].changed_groups.update(dv.routers[4].routes)
        dv.run_until_converged()
        self.assertEqual(forward_single_path(dv.routers, 1, 0, 7).path, (1, 4))

    def test_downstream_pressure_only_ranks_safe_successors(self):
        dv = network(((1, 2), (2, 4), (1, 3), (3, 4)))
        dv.run_until_converged()
        pressure = DownstreamPressureNetwork(dv)
        pressure.set_measurements({1: {2: 0.9, 3: 0.1}})
        pressure.run_until_converged()
        prices = pressure.destination_neighbor_prices("combined")
        result = forward_single_path(
            dv.routers, 1, 0, 7, destination_link_prices=prices
        )
        self.assertEqual(result.path, (1, 3, 4))
        self.assertTrue(result.reached)

    def test_forwarding_hysteresis_keeps_previous_safe_hop(self):
        dv = network(((1, 2), (2, 4), (1, 3), (3, 4)))
        dv.run_until_converged()
        result = forward_single_path(
            dv.routers, 1, 0, 7,
            destination_link_prices={(1, 0): {2: 0.20, 3: 0.18}},
            preferred_next_hops={(1, 0, 0): 2},
            switching_hysteresis=0.03,
        )
        self.assertEqual(result.path, (1, 2, 4))

    def test_downstream_pressure_expires_without_refresh(self):
        dv = network(((1, 2), (2, 4), (1, 3), (3, 4)))
        dv.run_until_converged()
        pressure = DownstreamPressureNetwork(dv, PressureConfig(
            entry_ttl_rounds=1, refresh_interval_rounds=0, ewma_alpha=1.0,
        ))
        pressure.set_measurements({1: {2: 0.9, 3: 0.1}})
        pressure.step()
        self.assertTrue(pressure.neighbor_values)
        pressure.changed.clear()
        pressure.step()
        pressure.step()
        self.assertFalse(pressure.neighbor_values)

    def test_bounded_stretch_uses_lateral_neighbor_without_loop(self):
        # 1-2-4是最短路；1-3-2-4多1跳，预算1时允许使用。
        dv = network(((1, 2), (2, 4), (1, 3), (3, 2)))
        dv.run_until_converged()
        dv.config = replace(dv.config, advertise_successors=True)
        for router in dv.routers.values():
            router.changed_groups.update(router.routes)
        dv.run_until_converged()
        result = forward_bounded_stretch(
            dv.routers, 1, 0, 7, extra_hop_budget=1,
            destination_link_prices={
                (1, 0): {2: 10.0, 3: 0.0},
                (3, 0): {1: 10.0, 2: 0.0},
                (2, 0): {1: 10.0, 3: 10.0, 4: 0.0},
            },
        )
        self.assertTrue(result.reached)
        self.assertFalse(result.looped)
        self.assertEqual(result.path, (1, 3, 2, 4))
        self.assertEqual(result.additive_stretch, 1)

    def test_bounded_stretch_rejects_detour_beyond_budget(self):
        dv = network(((1, 2), (2, 4), (1, 3), (3, 2)))
        dv.run_until_converged()
        dv.config = replace(dv.config, advertise_successors=True)
        for router in dv.routers.values():
            router.changed_groups.update(router.routes)
        dv.run_until_converged()
        result = forward_bounded_stretch(
            dv.routers, 1, 0, 7, extra_hop_budget=0,
            destination_link_prices={(1, 0): {2: 10.0, 3: 0.0}},
        )
        self.assertEqual(result.path, (1, 2, 4))
        self.assertEqual(result.additive_stretch, 0)

    def test_bounded_stretch_stale_detour_certificate_fails_without_loop(self):
        dv = network(((1, 2), (2, 4), (1, 3), (3, 2)))
        dv.run_until_converged()
        dv.config = replace(dv.config, advertise_successors=True)
        for router in dv.routers.values():
            router.changed_groups.update(router.routes)
        dv.run_until_converged()
        # 证书仍声称3可经2下降，但物理链路已删除；数据面必须安全失败。
        dv.remove_link(2, 3)
        result = forward_bounded_stretch(
            dv.routers, 1, 0, 7, extra_hop_budget=1,
            destination_link_prices={(1, 0): {2: 10.0, 3: 0.0}},
        )
        self.assertFalse(result.looped)
        self.assertNotIn((3, 2), tuple(zip(result.path, result.path[1:])))

    def test_bounded_stretch_rejects_previous_epoch_certificate(self):
        dv = network(((1, 2), (2, 4), (1, 3), (3, 2)), delay=2)
        dv.run_until_converged()
        dv.config = replace(dv.config, advertise_successors=True)
        for router in dv.routers.values():
            router.changed_groups.update(router.routes)
        dv.run_rounds(1)
        dv.begin_epoch(8, preserve_pending=True)
        result = forward_bounded_stretch(
            dv.routers, 1, 0, 8, extra_hop_budget=2,
            use_budget_without_price=True,
        )
        self.assertFalse(result.reached)
        self.assertFalse(result.looped)

    def test_bounded_stretch_rejects_asynchronous_rank_change(self):
        dv = network(((1, 2), (2, 4), (1, 3), (3, 2)))
        dv.run_until_converged()
        dv.config = replace(dv.config, advertise_successors=True)
        for router in dv.routers.values():
            router.changed_groups.update(router.routes)
        dv.run_until_converged()
        old = dv.routers[3].routes[0]
        dv.routers[3].routes[0] = replace(old, rank=old.rank + 1.0)
        result = forward_bounded_stretch(
            dv.routers, 1, 0, 7, extra_hop_budget=2,
            destination_link_prices={(1, 0): {2: 10.0, 3: 0.0}},
        )
        self.assertFalse(result.reached)
        self.assertFalse(result.looped)
        self.assertEqual(result.reason, "stale_neighbor_rank")

    def test_bounded_stretch_multiple_link_failure_remains_loop_free(self):
        dv = network(((1, 2), (2, 4), (1, 3), (3, 2), (3, 4)))
        dv.run_until_converged()
        dv.config = replace(dv.config, advertise_successors=True)
        for router in dv.routers.values():
            router.changed_groups.update(router.routes)
        dv.run_until_converged()
        dv.remove_link(2, 4)
        dv.remove_link(3, 4)
        for source in (1, 2, 3):
            result = forward_bounded_stretch(
                dv.routers, source, 0, 7, extra_hop_budget=2,
                use_budget_without_price=True,
            )
            self.assertFalse(result.looped)


if __name__ == "__main__":
    unittest.main()
