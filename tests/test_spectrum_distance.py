import copy
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import torch

from FastMapSolver import DownsampledSpectrumDistance, SusceptibilityDistance
from FastMapSolver import distance as distance_module
from FastMapSolver.distance import make_distance
from FastMapSolver.optimizer import _load_fastmap
from problems.plasmon import forward as forward_module
from problems.plasmon import problem as problem_module
from problems.plasmon.problem import PlasmonProblem


ROOT = Path(__file__).resolve().parents[1]


def example_problem(frequencies=None):
    config = json.loads((ROOT / "runs/distance_dataset.json").read_text())["problem"]
    config["n_points"] = 3
    if frequencies is not None:
        config.pop("frequency_range")
        config.pop("frequency_resolution")
        config["frequencies"] = frequencies
    return PlasmonProblem.from_config(config)


class SpectrumDistanceTests(unittest.TestCase):
    def test_fraction_count_endpoint_selection_and_decimal_rounding(self):
        p = example_problem()
        metric = DownsampledSpectrumDistance(p, fraction=0.1)
        self.assertEqual(metric.frequency_indices, tuple(range(0, 100, 11)))
        self.assertEqual(len(metric.frequencies), 10)
        self.assertEqual(metric.frequencies[0], p.frequencies[0])
        self.assertEqual(metric.frequencies[-1], p.frequencies[-1])
        self.assertEqual(len(DownsampledSpectrumDistance(p, fraction=0.101).frequencies), 11)
        self.assertEqual(len(DownsampledSpectrumDistance(p, fraction=0.07).frequencies), 7)
        self.assertEqual(DownsampledSpectrumDistance(p, fraction=1).frequency_indices, tuple(range(100)))
        self.assertEqual(DownsampledSpectrumDistance(p, fraction=1e-10).frequency_indices, (0,))
        single = DownsampledSpectrumDistance(example_problem([0.5]), fraction=0.1)
        self.assertEqual(single.frequencies, (0.5,))

    def test_selection_is_by_original_index_with_deterministic_integer_rounding(self):
        p = example_problem([0.7, 0.1, 1.5, 0.2, 0.9, 0.8, 1.2, 2.0])
        metric = DownsampledSpectrumDistance(p, fraction=0.5)
        self.assertEqual(metric.frequency_indices, (0, 2, 5, 7))
        self.assertEqual(metric.frequencies, (0.7, 1.5, 0.8, 2.0))

    def test_only_selected_frequencies_are_computed_and_match_full_forward(self):
        p = example_problem()
        metric = DownsampledSpectrumDistance(p, fraction=0.1)
        candidate = p.sample(4)
        canonical = metric.codec.decode(metric.codec.encode(candidate))
        with torch.no_grad():
            full = p.forward(canonical)
        expected = np.array([full.frequency_results[index].first_eels for index in metric.frequency_indices])
        with patch.object(distance_module, "forward_pass", wraps=distance_module.forward_pass) as forward, \
             patch.object(forward_module, "susceptibility_from_eigensystem", wraps=forward_module.susceptibility_from_eigensystem) as response, \
             patch.object(torch.linalg, "eigh", wraps=torch.linalg.eigh) as eigensystem:
            actual = metric.signature(candidate)
        self.assertEqual(forward.call_count, 1)
        self.assertEqual(tuple(forward.call_args.args[1]), metric.frequencies)
        self.assertEqual(response.call_count, 10)
        self.assertEqual(eigensystem.call_count, 1)
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)

    def test_rmse_preserves_raw_amplitude_and_canonical_cache(self):
        metric = DownsampledSpectrumDistance(example_problem([0.7, 0.1, 1.5]), fraction=0.5)
        self.assertAlmostEqual(metric.between_signatures([3, 4], [0, 0]), np.sqrt(12.5))
        self.assertAlmostEqual(metric.between_signatures([6, 8], [0, 0]), 2 * np.sqrt(12.5))
        self.assertEqual(metric.between_signatures([0, 0], [0, 0]), 0)
        candidate = metric.problem.sample(8).reshape(2, 3)
        with patch.object(distance_module, "forward_pass", wraps=distance_module.forward_pass) as forward:
            first = metric.signature(candidate)
            second = metric.signature(candidate[:, ::-1].copy())
        self.assertIs(first, second)
        self.assertFalse(first.flags.writeable)
        self.assertEqual(forward.call_count, 1)
        self.assertEqual(metric.diagnostics()["completed_sampled_frequency_evaluations"], 2)

    def test_invalid_fractions_shapes_and_nonfinite_values_are_rejected(self):
        p = example_problem()
        for fraction in (0, -0.1, 1.1, np.nan, np.inf, True, "0.1"):
            with self.subTest(fraction=fraction), self.assertRaises(ValueError):
                DownsampledSpectrumDistance(p, fraction=fraction)
        metric = DownsampledSpectrumDistance(p)
        for left, right in (([1], [2]), ([np.nan] * 10, [0] * 10), ([1j] * 10, [0] * 10)):
            with self.assertRaises(ValueError):
                metric.between_signatures(left, right)

    def test_failed_signature_is_logged_and_not_cached(self):
        metric = DownsampledSpectrumDistance(example_problem())
        candidate = metric.problem.sample(1)
        with patch.object(distance_module, "forward_pass", side_effect=RuntimeError("test")):
            with self.assertRaises(RuntimeError):
                metric.signature(candidate)
        self.assertEqual(metric.diagnostics()["signature_attempts"], 1)
        self.assertEqual(metric.diagnostics()["failed_signature_evaluations"], 1)
        self.assertEqual(metric.diagnostics()["completed_sampled_frequency_evaluations"], 0)
        metric.signature(candidate)
        self.assertEqual(metric.diagnostics()["signature_attempts"], 2)
        self.assertEqual(metric.diagnostics()["signature_evaluations"], 1)

    def test_distance_selection_and_legacy_frequency_api(self):
        p = example_problem()
        self.assertIsInstance(make_distance(p), SusceptibilityDistance)
        self.assertEqual(make_distance(p, frequency=0).frequency, 0)
        self.assertEqual(make_distance(p, {"type": "susceptibility", "frequency": 0}).frequency, 0)
        self.assertIsInstance(make_distance(p, {"type": "downsampled_spectrum", "fraction": 0.1}), DownsampledSpectrumDistance)
        for config, frequency in (({"type": "bad"}, None), ({"type": "downsampled_spectrum", "fraction": 0.1}, 0),
                                  ({"type": "susceptibility", "frequency": 0}, 1), ({"fraction": 0.1}, None)):
            with self.assertRaises(ValueError):
                make_distance(p, config, frequency=frequency)


class SpectrumDistanceIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            _load_fastmap()
        except ImportError as exc:
            raise unittest.SkipTest(str(exc))

    def test_objective_remains_full_spectrum_and_effective_settings_are_recorded(self):
        from FastMapSolver.__main__ import run_experiment

        config = json.loads((ROOT / "runs/fastmap_downsampled_smoke.json").read_text())
        config["problem"]["n_points"] = 3
        config.pop("target_positions")
        config["target_seed"] = 12
        config["solver"].update(pool_size=4, run={"seed": 7, "evaluation_budget": 4},
                                search={"num_starts": 1, "round_evaluation_budget": 2, "embedding_mode": "refit"})
        with patch.object(problem_module, "forward_pass", wraps=problem_module.forward_pass) as full, \
             patch.object(distance_module, "forward_pass", wraps=distance_module.forward_pass) as partial:
            result = run_experiment(copy.deepcopy(config))
        self.assertEqual(full.call_count, result["objective_evaluations"] + 2)
        self.assertTrue(all(len(call.args[1]) == 100 for call in full.call_args_list))
        self.assertTrue(all(len(call.args[1]) == 10 for call in partial.call_args_list))
        self.assertEqual(len(result["best_spectrum"]), 100)
        self.assertEqual(len(result["target_spectrum"]), 100)
        settings = result["effective_settings"]["distance"]
        self.assertEqual(settings["type"], "downsampled_spectrum")
        self.assertEqual(settings["fraction"], 0.1)
        self.assertEqual(settings["frequency_indices"], list(range(0, 100, 11)))
        self.assertEqual(settings["kind"], "rmse")
        stats = result["diagnostics"]["distance"]
        self.assertEqual(stats["signature_evaluations"], partial.call_count)
        self.assertEqual(stats["completed_sampled_frequency_evaluations"], 10 * partial.call_count)
        self.assertNotIn("susceptibility_distance", result["diagnostics"])


if __name__ == "__main__":
    unittest.main()
