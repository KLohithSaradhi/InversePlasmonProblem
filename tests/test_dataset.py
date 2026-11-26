import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from explore.fastmap_distance.dataset import ConfigurationDataset, estimate_storage, generate_dataset
from explore.fastmap_distance.validate import validate_dataset
from problems.plasmon.problem import PlasmonProblem
from solvers import get_solver


ROOT = Path(__file__).resolve().parents[1]


class DatasetTests(unittest.TestCase):
    def setUp(self):
        self.config = json.loads((ROOT / "runs/distance_dataset.json").read_text())
        self.config["n_configurations"] = 4
        self.config["problem"].update(n_points=4, frequencies=[0.2, 0.7, 1.5])
        self.config["problem"].pop("frequency_range")
        self.config["problem"].pop("frequency_resolution")

    def test_grid_sampling_occupancy_and_roundtrip(self):
        problem = PlasmonProblem.from_config(self.config["problem"])
        self.assertEqual(problem.grid_shape, (21, 21))
        self.assertEqual(problem.n_grid_sites, 441)
        for seed in range(20):
            positions = problem.coordinates(problem.sample(seed)).numpy()
            sites = np.rint(positions / 0.05).astype(int)
            self.assertEqual(len(np.unique(sites.T, axis=0)), 4)
            self.assertTrue(np.all((positions >= 0) & (positions <= 1)))
            np.testing.assert_allclose(positions, sites * 0.05, rtol=0, atol=1e-15)
        np.testing.assert_array_equal(problem.sample(42), problem.sample(42))
        self.assertEqual(PlasmonProblem.from_config(problem.to_config()).to_config(), problem.to_config())

    def test_grid_rejects_overlap_offgrid_outside_and_capacity(self):
        config = copy.deepcopy(self.config["problem"])
        config["n_points"] = 2
        problem = PlasmonProblem.from_config(config)
        for positions in ([[0, 0], [0, 0]], [[0, 0.025], [0, 0]], [[0, 1.05], [0, 0]]):
            with self.assertRaises(ValueError):
                problem.coordinates(positions)
        config["n_points"] = 442
        with self.assertRaisesRegex(ValueError, "only 441 sites"):
            PlasmonProblem.from_config(config)
        config.update(n_points=2, bounds=[0.3, 0.3], grid_spacing=0.1)
        self.assertEqual(PlasmonProblem.from_config(config).grid_shape, (4, 4))

    def test_resumed_generation_matches_uninterrupted_and_forward(self):
        original_threads = torch.get_num_threads()
        with tempfile.TemporaryDirectory() as temporary:
            resumed, direct = Path(temporary) / "resumed", Path(temporary) / "direct"
            first = generate_dataset(self.config, resumed, limit=2, progress=None)
            self.assertEqual(first["status"], "in_progress")
            self.assertEqual(first["completed_configurations"], 2)
            generate_dataset(self.config, resumed, resume=True, limit=1, progress=None)
            completed = generate_dataset(self.config, resumed, resume=True, progress=None)
            generate_dataset(self.config, direct, progress=None)
            self.assertEqual(completed["status"], "complete")
            self.assertEqual(len(completed["records"]), 4)
            a, b = ConfigurationDataset(resumed), ConfigurationDataset(direct)
            self.assertEqual(len(a), 4)
            for row_a, row_b in zip(a, b):
                for key in row_a:
                    np.testing.assert_array_equal(row_a[key], row_b[key])
            stored = a[0]
            with torch.no_grad():
                expected = a.problem.forward(stored["positions"])
            np.testing.assert_allclose(stored["V"], expected.coulomb_matrix.numpy(), rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(stored["H"], expected.hamiltonian.numpy(), rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(stored["susceptibility"], np.stack([v.susceptibility.numpy() for v in expected.frequency_results]), rtol=1e-11, atol=1e-12)
            np.testing.assert_allclose(stored["spectrum"], [v.first_eels for v in expected.frequency_results], rtol=1e-10, atol=1e-12)
            self.assertEqual(stored["susceptibility"].dtype, np.dtype("complex128"))
            self.assertGreater(float(np.abs(stored["susceptibility"].imag).max()), 0)
            audit = validate_dataset(resumed, recompute=2)
            self.assertEqual(audit["configurations_verified"], 4)
            self.assertEqual(audit["unique_occupancy_configurations"], 4)
            self.assertEqual(audit["max_recomputed_spectrum_error"], 0)
        self.assertEqual(torch.get_num_threads(), original_threads)

    def test_overwrite_and_resume_setting_changes_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "data"
            generate_dataset(self.config, path, limit=1, progress=None)
            with self.assertRaisesRegex(ValueError, "already exists"):
                generate_dataset(self.config, path, progress=None)
            changed = copy.deepcopy(self.config)
            changed["problem"]["grid_spacing"] = 0.1
            with self.assertRaisesRegex(ValueError, "changed"):
                generate_dataset(changed, path, resume=True, progress=None)
            with patch("explore.fastmap_distance.dataset._source_hash", return_value="changed"):
                with self.assertRaisesRegex(ValueError, "changed"):
                    generate_dataset(self.config, path, resume=True, progress=None)

    def test_modified_shard_is_detected_during_resume(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "data"
            generate_dataset(self.config, path, limit=1, progress=None)
            file = path / "config_000000.npz"
            with np.load(file, allow_pickle=False) as source:
                values = {key: source[key] for key in source.files}
            values["spectrum"] = values["spectrum"] + 1
            np.savez_compressed(file, **values)
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                generate_dataset(self.config, path, resume=True, progress=None)

    def test_failed_forward_is_logged_without_resampling(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "data"
            with patch.object(PlasmonProblem, "forward", side_effect=RuntimeError("test failure")) as forward:
                with self.assertRaisesRegex(RuntimeError, "no replacement was sampled"):
                    generate_dataset(self.config, path, progress=None)
                self.assertEqual(forward.call_count, 1)
            manifest = json.loads((path / "manifest.json").read_text())
            self.assertEqual(manifest["status"], "failed")
            self.assertEqual(manifest["records"], [])
            self.assertEqual(manifest["failures"][0]["config_id"], 0)
            self.assertEqual(list(path.glob("*.npz")), [])
            self.assertEqual(generate_dataset(self.config, path, resume=True, progress=None)["status"], "complete")

    def test_shared_problem_objective_and_solver_contract(self):
        problem = PlasmonProblem.from_config(self.config["problem"])
        target_positions = problem.sample(1)
        problem.target_spectrum = tuple(problem.spectrum(target_positions))
        self.assertEqual(problem.evaluate(target_positions), 0)
        result = get_solver("random_search")(problem, evaluation_budget=3, seed=7)
        self.assertEqual(result.evaluations, 3)
        self.assertEqual(problem.evaluate(result.best_candidate), result.best_objective)
        problem.coordinates(result.best_candidate)
        with self.assertRaisesRegex(ValueError, "grid occupancy"):
            get_solver("staged_reconstruction")(problem)
        with self.assertRaises(ValueError):
            get_solver("missing")

    def test_storage_estimate_includes_complex_precision(self):
        estimate = estimate_storage(self.config)
        self.assertEqual(estimate["shapes"]["susceptibility"], [3, 4, 4])
        expected = 8 * (2 * 4 + 2 * 3 + 2 * 4 * 4) + 16 * 3 * 4 * 4
        self.assertEqual(estimate["bytes_total_uncompressed"], 4 * expected)


if __name__ == "__main__":
    unittest.main()
