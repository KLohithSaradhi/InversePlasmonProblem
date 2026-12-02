import json
from pathlib import Path
import unittest

import numpy as np

from mutations import GridSamplingConfig, MixedGridSampler
from optimizer import create_optimizer
from optimizer import _load_fastmap
from problem import PlasmonProblem


ROOT = Path(__file__).resolve().parents[1]


def problem(n_points=3, bounds=(0.4, 0.4), spacing=0.1):
    config = json.loads((ROOT / "tests/fixtures/distance_dataset.json").read_text())["problem"]
    config.update(n_points=n_points, n_dimensions=len(bounds), bounds=bounds, grid_spacing=spacing,
                  frequencies=[0.2, 0.8, 1.4])
    config.pop("frequency_range")
    config.pop("frequency_resolution")
    return PlasmonProblem.from_config(config)


class GridSamplingTests(unittest.TestCase):
    def test_all_proposals_feasible_unique_and_reproducible(self):
        a, b = MixedGridSampler(problem(), seed=7), MixedGridSampler(problem(), seed=7)
        first, repeated = a.initial_pool(12), b.initial_pool(12)
        self.assertEqual(first.sites, repeated.sites)
        children = a.children(first.sites[:3], 30, probabilities=[0.5, 0.3, 0.2])
        repeated_children = b.children(repeated.sites[:3], 30, probabilities=[0.5, 0.3, 0.2])
        self.assertEqual(children.sites, repeated_children.sites)
        self.assertEqual(children.operators, repeated_children.operators)
        self.assertEqual(len(children.sites), 30)
        all_keys = first.sites + children.sites
        self.assertEqual(len(set(all_keys)), len(all_keys))
        for key in all_keys:
            self.assertEqual(a.codec.encode(a.codec.decode(key)), key)
        self.assertEqual(set(children.operators), {"local", "relocation", "restart"})

    def test_local_hops_move_exactly_one_axial_step_without_wrap(self):
        config = GridSamplingConfig(local_probability=1, relocation_probability=0, restart_probability=0)
        sampler = MixedGridSampler(problem(n_points=1, bounds=(0.1, 0.2)), config=config)
        self.assertEqual(sampler.codec.problem.grid_shape, (2, 3))
        self.assertEqual(set(sampler.local_hops((2,))), {(2, 1), (2, 5)})
        children = sampler.children([(2,)], 5)
        self.assertEqual(set(children.sites), {(1,), (5,)})
        self.assertEqual(children.stop_reason, "sampling_attempt_limit")
        for key in children.sites:
            before = np.array(np.unravel_index(2, (2, 3)))
            after = np.array(np.unravel_index(key[0], (2, 3)))
            self.assertEqual(int(np.abs(before - after).sum()), 1)

    def test_global_relocations_preserve_count_and_replace_up_to_configured_number(self):
        config = GridSamplingConfig(local_probability=0, relocation_probability=1, restart_probability=0, max_relocated_electrons=3)
        sampler = MixedGridSampler(problem(n_points=4), config=config, seed=9)
        parent = (0, 1, 2, 3)
        batch = sampler.children([parent], 30)
        self.assertEqual(len(batch.sites), 30)
        moved = [len(set(parent) - set(child)) for child in batch.sites]
        self.assertTrue(all(1 <= count <= 3 for count in moved))
        self.assertIn(3, moved)
        self.assertEqual(set(batch.operators), {"relocation"})

    def test_restarts_do_not_claim_a_parent(self):
        config = GridSamplingConfig(local_probability=0, relocation_probability=0, restart_probability=1)
        sampler = MixedGridSampler(problem(), config=config)
        batch = sampler.children([(0, 1, 2)], 10)
        self.assertEqual(batch.parent_indices, [None] * 10)
        self.assertEqual(set(batch.operators), {"restart"})

    def test_half_swap_translates_blocks_preserves_centre_and_is_reversible(self):
        sampler = MixedGridSampler(problem(n_points=4))
        parent = (0, 7, 14, 24)  # (0,0), (1,2), (2,4), (4,4) on a 5x5 grid.
        self.assertEqual(sampler.swap_halves(parent, 0), (9, 14, 15, 22))
        self.assertEqual(sampler.swap_halves(parent, 1), (3, 7, 11, 21))
        for axis in (0, 1):
            child = sampler.swap_halves(parent, axis)
            self.assertEqual(sampler.swap_halves(child, axis), parent)
            self.assertEqual(sampler.codec.encode(sampler.codec.decode(child)), child)
        # This is a block exchange, not reflection: x=0 goes to .3, not .4.
        one = MixedGridSampler(problem(n_points=1))
        self.assertEqual(one.swap_halves((0,), 0), (15,))

    def test_half_swap_on_even_axes_and_current_21_by_21_grid(self):
        even = MixedGridSampler(problem(n_points=2, bounds=(.3, .1)))
        self.assertEqual(even.codec.problem.grid_shape, (4, 2))
        self.assertEqual(even.swap_halves((0, 7), 0), (3, 4))
        self.assertEqual(even.swap_halves((0, 7), 1), (1, 6))
        current = MixedGridSampler(problem(n_points=3, bounds=(1., 1.), spacing=.05))
        parent = current.codec.encode([[0., .5, 1.], [.1, .2, .3]])
        expected = current.codec.encode([[.55, .5, .45], [.1, .2, .3]])
        self.assertEqual(current.swap_halves(parent, 0), expected)
        self.assertEqual(current.swap_halves(expected, 0), parent)

    def test_half_swap_only_logs_axes_parent_and_duplicate_rejection(self):
        config = GridSamplingConfig(local_probability=0, relocation_probability=0,
            restart_probability=0, half_swap_probability=1, attempts_per_child=10)
        a = MixedGridSampler(problem(), config=config, seed=9)
        b = MixedGridSampler(problem(), config=config, seed=9)
        parent = (0, 7, 14)
        batch = a.children([parent], 3)
        self.assertEqual(batch.sites, b.children([parent], 3).sites)
        self.assertEqual(len(batch.sites), 2)  # Only one swap per axis from this parent.
        self.assertEqual(set(batch.operators), {'half_swap_axis_0', 'half_swap_axis_1'})
        self.assertEqual(batch.parent_indices, [0, 0])
        self.assertEqual(batch.stop_reason, 'sampling_attempt_limit')
        self.assertEqual(batch.duplicate_rejections, batch.attempts - 2)
        self.assertEqual(sum(batch.diagnostics()['operator_counts'].values()), 2)
        # A layout invariant under a swap is rejected as an already-seen parent.
        one = MixedGridSampler(problem(n_points=1), config=config)
        unchanged = one.children([(12,)], 1)
        self.assertEqual(unchanged.sites, [])
        self.assertEqual(unchanged.duplicate_rejections, unchanged.attempts)

    def test_half_swaps_integrate_with_the_original_mixture(self):
        config = GridSamplingConfig(local_probability=.4, relocation_probability=.24,
            restart_probability=.16, half_swap_probability=.2)
        a = MixedGridSampler(problem(), config=config, seed=17)
        b = MixedGridSampler(problem(), config=config, seed=17)
        parents = a.initial_pool(12).sites
        self.assertEqual(parents, b.initial_pool(12).sites)
        batch, repeated = a.children(parents, 60), b.children(parents, 60)
        self.assertEqual(batch.sites, repeated.sites)
        self.assertEqual(batch.operators, repeated.operators)
        self.assertEqual(len(set(parents + batch.sites)), 72)
        self.assertEqual(set(batch.operators),
            {'local', 'relocation', 'restart', 'half_swap_axis_0', 'half_swap_axis_1'})
        for child, operator, parent in zip(batch.sites, batch.operators, batch.parent_indices):
            if operator.startswith('half_swap_axis_'):
                self.assertEqual(child, a.swap_halves(parents[parent], int(operator.rsplit('_', 1)[1])))

    def test_half_swap_requires_a_symmetric_nontrivial_grid_axis(self):
        config = GridSamplingConfig(local_probability=0, relocation_probability=0,
            restart_probability=0, half_swap_probability=1)
        for bounds in ((.25,), (.01,)):
            with self.assertRaisesRegex(ValueError, 'grid-aligned'):
                MixedGridSampler(problem(n_points=1, bounds=bounds), config=config)
        # A rectangular box can still use its one symmetric grid axis.
        sampler = MixedGridSampler(problem(n_points=1, bounds=(.25, .4)), config=config)
        self.assertEqual(sampler.children([(0,)], 1).operators, ['half_swap_axis_1'])
        for axis in (-1, 2, True, 1.5):
            with self.assertRaises(ValueError):
                sampler.swap_halves((0,), axis)

    def test_small_space_and_full_occupancy_terminate(self):
        sampler = MixedGridSampler(problem(n_points=2, bounds=(0.3,)))
        initial = sampler.initial_pool(10)
        self.assertEqual(len(initial.sites), 6)
        self.assertEqual(initial.stop_reason, "grid_space_exhausted")
        self.assertEqual(sampler.children(initial.sites, 1).sites, [])
        full = MixedGridSampler(problem(n_points=4, bounds=(0.3,)))
        self.assertEqual(full.initial_pool(8).sites, [(0, 1, 2, 3)])
        exhausted = full.children([(0, 1, 2, 3)], 1)
        self.assertEqual(exhausted.attempts, 0)
        self.assertEqual(exhausted.stop_reason, "grid_space_exhausted")

    def test_exhausted_local_neighborhood_reports_attempt_limit_not_global_exhaustion(self):
        config = GridSamplingConfig(local_probability=1, relocation_probability=0, restart_probability=0, attempts_per_child=5)
        sampler = MixedGridSampler(problem(n_points=1, bounds=(0.3,)), config=config)
        sampler.register([(0,), (1,)])
        batch = sampler.children([(0,)], 1)
        self.assertEqual(batch.sites, [])
        self.assertEqual(batch.attempts, 5)
        self.assertEqual(batch.duplicate_rejections, 5)
        self.assertEqual(batch.stop_reason, "sampling_attempt_limit")

    def test_invalid_settings_and_parent_weights(self):
        for config in ({"local_probability": -1}, {"restart_probability": 0.5}, {"max_relocated_electrons": 0},
                       {"half_swap_probability": -0.1}, {"half_swap_probability": float('nan')},
                       {"half_swap_probability": True}, {"half_swap_probability": .2}):
            with self.assertRaises(ValueError):
                GridSamplingConfig(**config)
        sampler = MixedGridSampler(problem())
        for weights in ([0], [float("nan")], [1, 2]):
            with self.assertRaises(ValueError):
                sampler.children([(0, 1, 2)], 1, probabilities=weights)


class GridOptimizerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            _load_fastmap()
        except ImportError as exc:
            raise unittest.SkipTest(str(exc))

    def test_hierarchical_search_uses_unique_grid_children_and_counts_costs(self):
        for mode in ("reuse", "refit"):
            with self.subTest(mode=mode):
                p = problem()
                optimizer = create_optimizer(
                    p, pool_size=12, run={"seed": 4, "evaluation_budget": 24},
                    search={"num_starts": 3, "round_evaluation_budget": 6, "embedding_mode": mode},
                )
                observed = []

                def objective(candidate):
                    key = optimizer.sampler.codec.encode(candidate)
                    observed.append(key)
                    return float(np.sum(candidate ** 2))

                result = optimizer.minimize(objective)
                self.assertEqual(result.evaluations, 24)
                self.assertEqual(len(set(observed)), len(observed))
                raw_losses = result.diagnostics["objective_loss_history"]
                events = result.diagnostics["evaluation_history"]
                self.assertEqual(len(raw_losses), result.evaluations)
                self.assertEqual([row["evaluation"] for row in events], list(range(1, 25)))
                np.testing.assert_allclose(np.minimum.accumulate(raw_losses), result.best_objective_history)
                for key, row in zip(observed, events):
                    self.assertEqual(optimizer.sampler.codec.encode(optimizer.candidates[row["candidate_index"]]), key)
                    self.assertAlmostEqual(row["loss"], float(np.sum(optimizer.sampler.codec.decode(key) ** 2)))
                keys = [optimizer.sampler.codec.encode(value) for value in optimizer.candidates]
                self.assertEqual(len(set(keys)), len(keys))
                self.assertGreater(result.diagnostics["rounds_started"], 1)
                self.assertEqual(result.diagnostics["susceptibility_distance"]["signature_evaluations"], len(keys))
                history = result.diagnostics["round_history"]
                self.assertEqual(sum(row["evaluations"] for row in history), 24)
                for row in history[1:]:
                    self.assertTrue(set(row["start_indices"]) & set(row["child_indices"]))
                    self.assertEqual(sum(row["grid_sampling"]["operator_counts"].values()), len(row["child_indices"]))
                    self.assertIsNone(row["sampling_sigma"])

    def test_optimizer_generates_and_logs_half_swap_children(self):
        variant = json.loads((ROOT / 'tests/fixtures/fastmap_freq5_starts10_halfswap.json').read_text())
        optimizer = create_optimizer(problem(), pool_size=12, sampling=variant['solver']['sampling'],
            run={'seed': 4, 'evaluation_budget': 36},
            search={'num_starts': 3, 'round_evaluation_budget': 6})
        result = optimizer.minimize(lambda candidate: float(np.sum(candidate ** 2)))
        self.assertEqual(result.evaluations, 36)
        swaps = 0
        for row in result.diagnostics['round_history'][1:]:
            for child, parent, operator in zip(row['child_indices'], row['parent_indices'],
                                               row['grid_sampling']['operators']):
                if operator.startswith('half_swap_axis_'):
                    axis = int(operator.rsplit('_', 1)[1])
                    parent_key = optimizer.sampler.codec.encode(optimizer.candidates[parent])
                    child_key = optimizer.sampler.codec.encode(optimizer.candidates[child])
                    self.assertEqual(child_key, optimizer.sampler.swap_halves(parent_key, axis))
                    swaps += 1
        self.assertGreater(swaps, 0)
        self.assertEqual(result.diagnostics['effective_settings']['sampling']['half_swap_probability'], .2)

    def test_finite_space_drains_unevaluated_candidates_and_stops(self):
        optimizer = create_optimizer(
            problem(n_points=1, bounds=(0.2,)), pool_size=2,
            run={"evaluation_budget": 20},
            search={"num_starts": 1, "round_evaluation_budget": 1},
        )
        result = optimizer.minimize(lambda x: float(np.sum(x)))
        self.assertEqual(result.evaluations, 3)
        self.assertEqual(result.diagnostics["stop_reason"], "grid_space_exhausted")
        self.assertEqual(result.diagnostics["archive_drain_evaluations"], 1)
        self.assertEqual(sum(row["evaluations"] for row in result.diagnostics["round_history"]) + 1, 3)

    def test_fully_occupied_grid_is_evaluated_once(self):
        optimizer = create_optimizer(problem(n_points=3, bounds=(0.2,)), pool_size=32,
                                     run={"evaluation_budget": 20})
        result = optimizer.minimize(lambda x: float(np.sum(x)))
        self.assertEqual(result.evaluations, 1)
        self.assertEqual(result.diagnostics["stop_reason"], "grid_space_exhausted")

    def test_partial_replace_all_pool_keeps_old_ids_and_starts_a_child(self):
        optimizer = create_optimizer(
            problem(n_points=1, bounds=(0.3,)), pool_size=3,
            run={"evaluation_budget": 20},
            search={"num_starts": 1, "round_evaluation_budget": 1, "pool_update": "replace_all"},
        )
        observed = []

        def objective(candidate):
            observed.append(optimizer.sampler.codec.encode(candidate))
            return float(np.sum(candidate))

        result = optimizer.minimize(objective)
        self.assertEqual(result.evaluations, 4)
        self.assertEqual(len(set(observed)), 4)
        child_round = result.diagnostics["round_history"][1]
        self.assertEqual(child_round["grid_sampling"]["fallback_retained"], 2)
        self.assertTrue(set(child_round["start_indices"]) & set(child_round["child_indices"]))
        self.assertEqual(result.diagnostics["stop_reason"], "grid_space_exhausted")

    def test_gaussian_settings_and_disabled_cache_are_rejected(self):
        with self.assertRaises(ValueError):
            create_optimizer(problem(), search={"sigma_decay": 0.7})
        with self.assertRaises(ValueError):
            create_optimizer(problem(), run={"cache_objectives": False})

    def test_problem_size_and_seeded_target_are_controlled_by_config(self):
        from tests.helpers import run_experiment

        config = json.loads((ROOT / "tests/fixtures/fastmap_grid.json").read_text())
        config["problem"].update(n_points=4, frequencies=[0.1, 0.5, 1.0])
        config["problem"].pop("frequency_range")
        config["problem"].pop("frequency_resolution")
        config.pop("target_positions")
        config["target_seed"] = 19
        config["solver"].update(pool_size=4, run={"seed": 7, "evaluation_budget": 3},
                                search={"num_starts": 1, "round_evaluation_budget": 2, "embedding_mode": "refit"})
        callbacks = []
        result = run_experiment(config, evaluation_callback=callbacks.append)
        expected = PlasmonProblem.from_config(config["problem"]).sample(19).reshape(2, 4)
        np.testing.assert_array_equal(result["target_positions"], expected)
        self.assertEqual(result["problem"]["n_points"], 4)
        self.assertEqual(result["objective_evaluations"], len(callbacks))
        self.assertEqual(result["effective_settings"]["search"]["max_neighbors"], 150)


if __name__ == "__main__":
    unittest.main()
