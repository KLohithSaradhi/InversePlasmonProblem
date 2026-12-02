"""Peak matching behavior, objective isolation, logging and durable replay."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from contextlib import redirect_stdout
import io
import json
import csv

import numpy as np

from objectives import PeakObjective, normalize_objective
from optimizer import solve, create_optimizer
from checkpoint import ForwardCheckpoint, checkpoint_forward_calls
from tests.test_fastmap_sampling import problem


class PeakObjectiveTests(unittest.TestCase):
    def setUp(self):
        self.f = np.linspace(.1, 10., 2001)

    def peak(self, center, height=1., width=.02):
        return height / (1 + ((self.f-center)/width)**2)

    def test_identity_and_component_sum_have_no_mse_term(self):
        target = self.peak(3) + self.peak(7, .7)
        scorer = PeakObjective(self.f, target)
        self.assertAlmostEqual(scorer(target)["objective"], 0, places=14)
        metrics = scorer(self.peak(3.4))
        self.assertAlmostEqual(metrics["objective"], sum(metrics[k] for k in (
            "peak_frequency_loss", "peak_height_loss", "peak_width_loss", "missing_peak_penalty", "extra_peak_penalty")))
        self.assertEqual(scorer.settings()["spectrum_mse_weight"], 0)

    def test_moving_a_peak_closer_improves_loss(self):
        scorer = PeakObjective(self.f, self.peak(3))
        self.assertLess(scorer(self.peak(3.1))["objective"], scorer(self.peak(4))["objective"])

    def test_empty_and_suppressed_responses_cannot_win(self):
        target = self.peak(3)
        scorer = PeakObjective(self.f, target)
        self.assertEqual(scorer(np.zeros_like(target))["objective"], 1)
        self.assertEqual(scorer(target * .01)["candidate_peak_count"], 0)
        self.assertGreater(scorer(target * .01)["objective"], scorer(self.peak(3.2))["objective"])

    def test_missing_extra_height_and_width_penalties(self):
        target = self.peak(3) + self.peak(7, .7)
        scorer = PeakObjective(self.f, target)
        missing = scorer(self.peak(3))
        extra = scorer(target + self.peak(5))
        self.assertGreater(missing["missing_peak_penalty"], 0)
        self.assertGreater(extra["extra_peak_penalty"], 0)
        self.assertEqual(extra["unmatched_candidate_peaks"], 1)
        one = PeakObjective(self.f, self.peak(3))
        self.assertGreater(one(self.peak(3, .5))["peak_height_loss"], 0)
        self.assertGreater(one(self.peak(3, width=.1))["peak_width_loss"], 0)

    def test_matching_is_one_to_one_and_tolerance_is_reported(self):
        target = self.peak(3) + self.peak(7)
        scorer = PeakObjective(self.f, target, {"type": "peaks", "frequency_tolerance": .2})
        metrics = scorer(self.peak(2.9) + self.peak(3.1))
        self.assertLessEqual(metrics["matched_peaks_within_tolerance"], 1)
        self.assertEqual(len({m["target"] for m in metrics["assignments"]}), len(metrics["assignments"]))

    def test_zero_target_and_endpoint_peaks_are_explicit(self):
        zero = np.zeros_like(self.f)
        self.assertEqual(PeakObjective(self.f, zero)(zero)["objective"], 0)
        edge = self.peak(self.f[0])
        scorer = PeakObjective(self.f, edge)
        self.assertTrue(scorer.target_peaks[0]["endpoint"])
        self.assertEqual(scorer(edge)["objective"], 0)

    def test_frequency_order_and_invalid_settings(self):
        target = self.peak(3)
        a = PeakObjective(self.f, target)(self.peak(4))["objective"]
        b = PeakObjective(self.f[::-1], target[::-1])(self.peak(4)[::-1])["objective"]
        self.assertEqual(a, b)
        for config in ({"type": "other"}, {"type": "peaks", "mse_weight": .01},
                       {"type": "peaks", "top_k": True}, {"type": "peaks", "missing_penalty": -1}):
            with self.assertRaises(ValueError):
                normalize_objective(config)

    def test_opposite_ranking_from_mse_and_only_one_spectrum_call(self):
        target, shifted = self.peak(3), self.peak(3.4)
        zero = np.zeros_like(target)
        self.assertLess(np.mean((target-zero)**2), np.mean((target-shifted)**2))
        p = problem()
        p.frequencies, p.target_spectrum = tuple(self.f), tuple(target)
        p.objective = {"type": "peaks"}
        with patch.object(p, "spectrum", return_value=shifted) as spectrum:
            loss = p.evaluate(p.sample(4))
        self.assertEqual(spectrum.call_count, 1)
        self.assertLess(loss, p.score_spectrum(zero)["objective"])
        self.assertAlmostEqual(p._last_evaluation_metrics["spectrum_mse"], np.mean((target-shifted)**2))

    def test_optimizer_selects_peak_loss_even_when_mse_disagrees(self):
        p = problem(n_points=1, bounds=(.1,), spacing=.1)
        target, shifted = self.peak(3), self.peak(3.4)
        p.frequencies, p.target_spectrum = tuple(self.f), tuple(target)
        p.objective = {"type": "peaks"}
        def spectrum(candidate):
            return shifted if float(np.asarray(candidate).reshape(-1)[0]) > .05 else np.zeros_like(target)
        with patch.object(p, "spectrum", side_effect=spectrum):
            result = solve(p, pool_size=2, distance={"type": "bare_transitions"},
                           run={"seed": 7, "evaluation_budget": 2},
                           search={"num_starts": 2, "k": 1, "round_evaluation_budget": 2, "retain_global_best": True})
        self.assertGreater(result.best_candidate[0], .05)
        records = result.diagnostics["evaluation_history"]
        self.assertEqual(len(records), 2)
        self.assertTrue(all("spectrum_mse" in r and "incumbent_spectrum_mse" in r for r in records))
        chosen = min(records, key=lambda r: r["loss"])
        self.assertGreater(chosen["spectrum_mse"], min(r["spectrum_mse"] for r in records))

    def test_checkpoint_recovery_retains_peak_and_mse_records(self):
        with tempfile.TemporaryDirectory() as directory:
            def run(name, recover=None, stop=None):
                p = problem()
                p.frequencies = tuple(np.linspace(.1, 12, 81))
                p.target_spectrum = tuple(p.spectrum(p.sample(19)))
                p.objective = {"type": "peaks"}
                cache = ForwardCheckpoint(Path(directory) / name, "peak-replay", recover)
                with checkpoint_forward_calls(cache):
                    optimizer = create_optimizer(p, pool_size=4, distance={"type": "casida"},
                                                 run={"seed": 7, "evaluation_budget": 8},
                                                 search={"num_starts": 2, "k": 2, "round_evaluation_budget": 4,
                                                         "retain_global_best": True})
                    while not optimizer.is_done:
                        request = optimizer.ask()
                        optimizer.tell(request, p.evaluate(request.value))
                        if optimizer.num_tell == stop:
                            break
                    result = optimizer.result()
                return result, cache.stats
            full, _ = run("full.sqlite3")
            run("partial.sqlite3", stop=3)
            resumed, stats = run("resumed.sqlite3", Path(directory) / "partial.sqlite3")
            self.assertEqual(full.diagnostics["evaluation_history"], resumed.diagnostics["evaluation_history"])
            self.assertEqual(stats["objective_restored"], 3)

    def test_full_run_logs_both_scores_and_verifies_active_objective(self):
        from execution import run
        from tests.helpers import convert_fixture
        p = problem()
        config = p.to_config()
        config["frequencies"] = np.linspace(.1, 12, 81).tolist()
        config["objective"] = {"type": "peaks"}
        trial = {"problem": config, "target_positions": p.coordinates(p.sample(19)).tolist(),
                 "solver": {"pool_size": 4, "distance": {"type": "casida"},
                            "run": {"seed": 7, "evaluation_budget": 8},
                            "search": {"num_starts": 2, "k": 2, "round_evaluation_budget": 4,
                                       "retain_global_best": True}}}
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            root = Path(directory)
            (root / "config.json").write_text(json.dumps(trial))
            output = run(convert_fixture(trial),root / "run") / "seed_7/trial"
            result = json.loads((output / "results.json").read_text())
            rows = list(csv.DictReader((output / "evaluations.csv").open()))
            self.assertEqual(result["objective_settings"]["type"], "peaks")
            self.assertEqual(result["objective_settings"]["spectrum_mse_weight"], 0)
            self.assertAlmostEqual(result["best_objective"], min(float(r["loss"]) for r in rows))
            with np.load(output / "best.npz") as arrays:
                self.assertAlmostEqual(result["objective_metrics"]["spectrum_mse"],np.mean((arrays["target_spectrum"]-arrays["spectrum"])**2))
            self.assertTrue(all("spectrum_mse" in r and "incumbent_spectrum_mse" in r for r in rows))
            self.assertTrue((output / "summary.png").exists())


if __name__ == "__main__":
    unittest.main()
