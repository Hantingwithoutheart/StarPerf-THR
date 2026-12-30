"""LHR-Adaptive 单元测试。"""

import unittest
import numpy as np

from src.XML_constellation.constellation_traffic.ground_demand.pipeline_config import N_SATS
from src.XML_constellation.topology_pipeline.resilient.optimizer import RepairMove
from src.XML_constellation.topology_pipeline.resilient.lhr.candidates import (
    HopCandidate,
    HopKeepValue,
    compute_hop_keep_values,
    generate_hop_candidates,
    refresh_hop_candidate,
)
from src.XML_constellation.topology_pipeline.resilient.lhr.clusters import (
    HopCluster,
    build_hop_clusters,
    select_hop_clusters,
)
from src.XML_constellation.topology_pipeline.resilient.lhr.state import (
    HopPath,
    HopState,
)
from src.XML_constellation.topology_pipeline.resilient.lhr.local_evaluator import (
    LocalCommodity,
    LocalHopProblem,
    LocalHopScore,
    evaluate_local_hop_candidate,
    refresh_local_hop_problem,
)
from src.XML_constellation.topology_pipeline.resilient.lhr.ownership import (
    CoreOwnership,
    approve_owned_candidates,
    assign_core_ownership,
)
from src.XML_constellation.topology_pipeline.resilient.lhr.round_diagnostics import (
    action_fingerprint,
)
from src.XML_constellation.topology_pipeline.resilient.lhr.optimizer import (
    ADAPTIVE_EPSILON_ROUND,
    ADAPTIVE_MIN_REMAINING_CANDIDATES,
    ADAPTIVE_ROUND_BUDGETS,
    optimize_hop_topology,
)


def _state() -> HopState:
    shape = (N_SATS + 1, 1)
    traffic = np.zeros(shape)
    traffic[1, 0] = 10.0
    traffic[2, 0] = 8.0
    remaining = np.full(shape, np.inf)
    remaining[1:5, 0] = (3.0, 2.0, 1.0, 0.0)
    work = np.zeros(N_SATS + 1)
    work[1:3] = (30.0, 16.0)
    return HopState(
        destination_traffic=traffic,
        remaining_hops=remaining.copy(),
        tree_hops=remaining.copy(),
        hop_work=work,
        paths=(), directed_edge_traffic={}, total_traffic_mbps=10.0,
    )


class LHRTest(unittest.TestCase):
    def test_frozen_adaptive_defaults(self):
        self.assertEqual(ADAPTIVE_ROUND_BUDGETS, (8, 8, 8))
        self.assertEqual(ADAPTIVE_EPSILON_ROUND, 0.10)
        self.assertEqual(ADAPTIVE_MIN_REMAINING_CANDIDATES, 4)

    def test_round_move_budgets_must_be_positive(self):
        with self.assertRaisesRegex(ValueError, "非空正整数序列"):
            optimize_hop_topology(
                np.zeros((N_SATS, 3)), np.empty((0, 2), dtype=np.int16),
                None, frozenset(), round_move_budgets=(6, 0, 5),
            )

    def test_adaptive_stopping_parameters_are_validated(self):
        with self.assertRaisesRegex(ValueError, "epsilon_round"):
            optimize_hop_topology(
                np.zeros((N_SATS, 3)), np.empty((0, 2), dtype=np.int16),
                None, frozenset(), epsilon_round=1.1,
            )
        with self.assertRaisesRegex(ValueError, "min_remaining_candidates"):
            optimize_hop_topology(
                np.zeros((N_SATS, 3)), np.empty((0, 2), dtype=np.int16),
                None, frozenset(), min_remaining_candidates=-1,
            )

    def test_cluster_admits_latent_shortcut_node(self):
        state = _state()
        clusters = build_hop_clusters(
            state, {1: (3, 4), 2: (4,), 3: (), 4: ()},
            max_clusters=1, max_satellites=4,
        )
        self.assertEqual(len(clusters), 1)
        self.assertIn(4, clusters[0].shortcut_nodes)

    def test_candidate_gain_is_traffic_times_saved_hops(self):
        state = _state()
        cluster = HopCluster(0, 1, (), (), (4,), (1, 4), 30.0)
        candidates = generate_hop_candidates(
            [cluster], state, {1: (4,), 4: (1,)},
            {(1, 2)}, frozenset(),
        )
        self.assertEqual(len(candidates), 1)
        self.assertEqual(candidates[0].move.kind, "add")
        self.assertAlmostEqual(candidates[0].analytic_hop_work_saving, 20.0)

    def test_duplicate_candidate_keeps_all_supporting_clusters(self):
        state = _state()
        clusters = [
            HopCluster(0, 1, (), (), (4,), (1, 4), 30.0),
            HopCluster(1, 1, (), (), (4,), (1, 4), 30.0),
        ]
        candidates = generate_hop_candidates(
            clusters, state, {1: (4,), 4: (1,)},
            {(1, 2)}, frozenset(),
        )
        self.assertEqual(len(candidates), 1)
        self.assertEqual(candidates[0].supporting_clusters, (0, 1))

    def test_marginal_selection_prefers_distinct_path(self):
        shape = (N_SATS + 1, 2)
        traffic = np.zeros(shape)
        remaining = np.full(shape, np.inf)
        work = np.zeros(N_SATS + 1)
        for node, hops in ((1, 3), (2, 2), (3, 1), (4, 0)):
            traffic[node, 0] = 10.0
            remaining[node, 0] = float(hops)
            work[node] = 10.0 * hops
        for node, hops in ((10, 2), (11, 1), (12, 0)):
            traffic[node, 1] = 8.0
            remaining[node, 1] = float(hops)
            work[node] = 8.0 * hops
        state = HopState(
            destination_traffic=traffic,
            remaining_hops=remaining.copy(),
            tree_hops=remaining.copy(),
            hop_work=work,
            paths=(
                HopPath(1, 0, 10.0, (1, 2, 3, 4)),
                HopPath(10, 1, 8.0, (10, 11, 12)),
            ),
            directed_edge_traffic={},
            total_traffic_mbps=18.0,
        )
        result = select_hop_clusters(
            state, {}, max_clusters=2, max_satellites=4,
            max_memberships=2, top_groups=1,
            selection_mode="marginal_coverage", provisional_multiplier=3,
        )
        self.assertEqual([cluster.seed for cluster in result.clusters], [1, 10])
        self.assertGreater(result.diagnostics["coverage_fraction"], 0.99)

    def test_local_evaluator_counts_removed_edge_damage(self):
        state = _state()
        problem = LocalHopProblem(
            cluster_id=0,
            nodes=frozenset({1, 2, 3, 4}),
            internal_edges=frozenset({(1, 2), (2, 3), (3, 4)}),
            boundary_edges=frozenset(),
            commodities=(LocalCommodity(1, 0, 10.0),),
        )
        move = RepairMove(frozenset({(1, 4)}), frozenset(), 20.0, "add", 0)
        candidate = HopCandidate(move, 1, 4, (0,), 10.0, 20.0, 0.0, 20.0)
        score = evaluate_local_hop_candidate(problem, state, candidate)
        self.assertAlmostEqual(score.baseline_hop_work, 30.0)
        self.assertAlmostEqual(score.candidate_hop_work, 10.0)
        self.assertAlmostEqual(score.net_hop_work_saving, 20.0)

    def test_core_owner_is_unique_while_context_can_overlap(self):
        state = _state()
        clusters = [
            HopCluster(0, 1, (2,), (), (4,), (1, 2, 4), 30.0),
            HopCluster(1, 2, (1,), (), (4,), (1, 2, 4), 16.0),
        ]
        ownership = assign_core_ownership(clusters, state)
        self.assertEqual(len(ownership.owner_by_satellite), 2)
        self.assertEqual(ownership.diagnostics["core_overlap_count"], 0)
        self.assertGreater(ownership.diagnostics["context_duplicate_memberships"], 0)

    def test_cross_core_consent_allows_bounded_asymmetric_damage(self):
        state = _state()
        candidate = HopCandidate(
            RepairMove(frozenset({(1, 2)}), frozenset(), 20.0, "add", 0),
            1, 2, (0,), 10.0, 20.0, 0.0, 20.0, (0,),
        )
        ownership = CoreOwnership(
            owner_by_satellite={1: 0, 2: 1},
            claims_by_satellite={1: (0,), 2: (1,)},
            core_by_cluster={0: (1,), 1: (2,)},
            context_by_cluster={0: (2,), 1: (1,)},
            self_owned_satellites=frozenset(),
            unavailable_satellites=frozenset(),
            diagnostics={},
        )

        class StubEvaluator:
            def __init__(self, gain):
                self.gain = gain

            def score(self, _candidate):
                return LocalHopScore(100.0, 100.0 - self.gain, self.gain, 10.0)

        result = approve_owned_candidates(
            [candidate], ownership,
            {0: StubEvaluator(20.0), 1: StubEvaluator(-5.0)},
            owner_damage_fraction=0.50,
        )
        self.assertEqual(len(result.approved), 1)
        self.assertEqual(result.diagnostics["cross_core_accepted_count"], 1)

    def test_oracle_pool_can_defer_the_local_positive_gate(self):
        candidate = HopCandidate(
            RepairMove(frozenset({(1, 2)}), frozenset(), 5.0, "add", 0),
            1, 2, (0,), 10.0, 5.0, 0.0, 5.0, (0,),
        )
        ownership = CoreOwnership(
            owner_by_satellite={1: 0, 2: 0},
            claims_by_satellite={1: (0,), 2: (0,)},
            core_by_cluster={0: (1, 2)}, context_by_cluster={0: ()},
            self_owned_satellites=frozenset(),
            unavailable_satellites=frozenset(), diagnostics={},
        )

        class NegativeEvaluator:
            def score(self, _candidate):
                return LocalHopScore(100.0, 101.0, -1.0, 10.0)

        default = approve_owned_candidates(
            [candidate], ownership, {0: NegativeEvaluator()}
        )
        replacement = approve_owned_candidates(
            [candidate], ownership, {0: NegativeEvaluator()},
            require_positive_proposer=False,
        )
        self.assertEqual(len(default.approved), 0)
        self.assertEqual(len(replacement.approved), 1)

    def test_self_owned_satellite_can_lease_a_removable_port(self):
        candidate = HopCandidate(
            RepairMove(
                frozenset({(1, 4)}), frozenset({(4, 5)}),
                15.0, "one_replace", 0,
            ),
            1, 4, (0,), 10.0, 20.0, 5.0, 15.0, (0,),
        )
        ownership = CoreOwnership(
            owner_by_satellite={1: 0},
            claims_by_satellite={1: (0,)},
            core_by_cluster={0: (1,)},
            context_by_cluster={0: (4,)},
            self_owned_satellites=frozenset({4, 5}),
            unavailable_satellites=frozenset(),
            diagnostics={},
        )

        class StubEvaluator:
            def score(self, _candidate):
                return LocalHopScore(100.0, 80.0, 20.0, 10.0)

        result = approve_owned_candidates(
            [candidate], ownership, {0: StubEvaluator()},
            allow_self_ownership=True,
            keep_values={(4, 5): HopKeepValue((4, 5), 5.0, 10.0, False, False)},
        )
        self.assertEqual(len(result.approved), 1)
        self.assertEqual(
            result.diagnostics["self_ownership"]["recovered_candidate_count"], 1
        )

    def test_owner_aware_generation_uses_core_as_source_only(self):
        state = _state()
        clusters = [
            HopCluster(0, 1, (), (), (4,), (1, 4), 30.0),
            HopCluster(1, 1, (), (), (4,), (1, 4), 30.0),
        ]
        candidates = generate_hop_candidates(
            clusters, state, {1: (4,), 4: (1,)},
            {(1, 2)}, frozenset(), source_owner_by_node={1: 0},
        )
        self.assertEqual(len(candidates), 1)
        self.assertEqual(candidates[0].supporting_clusters, (0,))

    def test_round_two_candidate_uses_updated_local_remaining_hops(self):
        state = _state()
        cluster = HopCluster(0, 1, (), (), (4,), (1, 4), 30.0)
        candidates = generate_hop_candidates(
            [cluster], state, {1: (4,), 4: (1,)},
            {(1, 2)}, frozenset(),
            remaining_hops_by_cluster={0: {0: {1: 1.0, 4: 0.0}}},
        )
        self.assertEqual(candidates, [])

    def test_episode_new_edge_is_protected_from_later_removal(self):
        values = compute_hop_keep_values(
            {(1, 2)}, _state(), protected_edges=frozenset({(1, 2)})
        )
        self.assertTrue(values[(1, 2)].fixed)
        self.assertFalse(values[(1, 2)].removable)

    def test_refresh_local_problem_keeps_scope_and_updates_edges(self):
        problem = LocalHopProblem(
            cluster_id=0,
            nodes=frozenset({1, 2, 3}),
            internal_edges=frozenset({(1, 2), (2, 3)}),
            boundary_edges=frozenset({(3, 4)}),
            commodities=(LocalCommodity(1, 0, 10.0),),
        )
        refreshed = refresh_local_hop_problem(
            problem, {(1, 3), (2, 4), (8, 9)}
        )
        self.assertEqual(refreshed.nodes, problem.nodes)
        self.assertEqual(refreshed.commodities, problem.commodities)
        self.assertEqual(refreshed.internal_edges, frozenset({(1, 3)}))
        self.assertEqual(refreshed.boundary_edges, frozenset({(2, 4)}))

    def test_residual_only_refreshes_value_without_changing_action(self):
        state = _state()
        cluster = HopCluster(0, 1, (), (), (4,), (1, 4), 30.0)
        original = generate_hop_candidates(
            [cluster], state, {1: (4,), 4: (1,)},
            {(1, 2)}, frozenset(),
        )[0]
        refreshed, reason = refresh_hop_candidate(
            original, state, {(1, 2)}, frozenset(),
            compute_hop_keep_values({(1, 2)}, state),
            {0: {0: {1: 2.0, 4: 0.0}}},
        )
        self.assertEqual(reason, "refreshed")
        self.assertEqual(refreshed.move.additions, original.move.additions)
        self.assertEqual(refreshed.move.removals, original.move.removals)
        self.assertAlmostEqual(refreshed.analytic_hop_work_saving, 10.0)

    def test_candidate_pool_fingerprint_ignores_order(self):
        state = _state()
        cluster = HopCluster(0, 1, (), (), (4,), (1, 4), 30.0)
        candidates = generate_hop_candidates(
            [cluster], state, {1: (4,), 4: (1,)},
            {(1, 2)}, frozenset(),
        )
        self.assertEqual(
            action_fingerprint(candidates), action_fingerprint(tuple(reversed(candidates)))
        )


if __name__ == "__main__":
    unittest.main()
