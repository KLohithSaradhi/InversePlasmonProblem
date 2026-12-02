"""Numerical and acceptance checks for the experimental reverse solver."""

import copy
import json
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from forward import first_eels, first_eels_tensor, forward_pass
from staged_reconstruction import InverseSettings, inverse_pass, run_problem


ROOT = Path(__file__).resolve().parent


class InverseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.problem = json.loads((ROOT / "tests/fixtures/staged_reconstruction.json").read_text())
        # Numerical regression settings must not follow edits to the run example.
        cls.problem["solver"] = {
            "max_iterations": 10, "inner_steps": 60, "learning_rate": 0.01,
            "delta_divisor": 10.0, "proximity_weight": 1e-4,
            "spectrum_rmse_tolerance": 1e-5, "backtracking_steps": 8,
            "gradient_clip": 10.0,
        }
        cls.physical = cls.problem["physical"]

    def test_existing_forward_example_regression(self):
        payload = json.loads((ROOT / "tests/fixtures/forward_triangle.json").read_text())
        result = forward_pass(**payload)
        # Recorded from the original forward.py before extracting shared routines.
        expected = torch.tensor([
            3.1384449191708274e-05, 0.00016411467552436432,
            0.00038016473078063127, 0.0015733674976222216,
        ], dtype=torch.float64)
        actual = torch.tensor([item.first_eels for item in result.frequency_results], dtype=torch.float64)
        torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-12)

    def test_coordinate_gradient_agrees_with_finite_difference(self):
        positions = torch.tensor(self.problem["target_positions"], dtype=torch.float64, requires_grad=True)

        def value(coordinates):
            result = forward_pass(coordinates, [1.1, 2.2, 3.3], **self.physical)
            return sum(first_eels_tensor(item.dielectric_eigenvalues) for item in result.frequency_results)

        gradient, = torch.autograd.grad(value(positions), positions)
        self.assertTrue(bool(torch.isfinite(gradient).all()))
        numerical = torch.zeros_like(positions)
        step = 1e-6
        for row in range(positions.shape[0]):
            for column in range(positions.shape[1]):
                plus, minus = positions.detach().clone(), positions.detach().clone()
                plus[row, column] += step
                minus[row, column] -= step
                numerical[row, column] = (value(plus) - value(minus)) / (2 * step)
        torch.testing.assert_close(gradient, numerical, rtol=1e-4, atol=1e-7)

    def test_first_eels_batched_values_and_gradient(self):
        eigenvalues = torch.tensor([
            [1 + 0.2j, 0.1 + 0.3j], [2 + 0.1j, 0.3 + 0.2j],
        ], dtype=torch.complex128, requires_grad=True)
        values = first_eels_tensor(eigenvalues)
        self.assertEqual(values.tolist(), [first_eels(row) for row in eigenvalues.detach()])
        values.sum().backward()
        self.assertTrue(bool(torch.isfinite(eigenvalues.grad).all()))
        with self.assertRaises(ValueError):
            first_eels(torch.tensor([], dtype=torch.complex128))

    def test_reverse_sweep_improves_verified_spectrum(self):
        problem = copy.deepcopy(self.problem)
        problem["solver"]["max_iterations"] = 1
        problem["solver"]["save_intermediates"] = True
        result = run_problem(problem)
        self.assertLess(result["final_mse"], result["initial_mse"])
        self.assertNotEqual(result["status"], "converged")
        self.assertEqual(len(result["history"][0]["stages"]), 5)
        for stage in result["history"][0]["stages"]:
            self.assertLessEqual(stage["final_loss"], stage["initial_loss"])
            self.assertIn("reconstructed", stage)
        positions = torch.tensor(result["positions"], dtype=torch.float64)
        self.assertTrue(bool(((positions >= 0) & (positions <= 1)).all()))
        checked = forward_pass(positions, result["frequencies"], **self.physical)
        target = torch.tensor(result["target_spectrum"], dtype=torch.float64)
        actual = torch.tensor([v.first_eels for v in checked.frequency_results], dtype=torch.float64)
        self.assertAlmostEqual(float((actual - target).square().mean()), result["final_mse"], places=12)
        json.dumps(result, allow_nan=False)

    def test_synthetic_target_does_not_leak_geometry_into_solver(self):
        problem = copy.deepcopy(self.problem)
        problem["solver"].update(max_iterations=1, inner_steps=2)
        synthetic = run_problem(problem)
        problem["target_spectrum"] = synthetic["target_spectrum"]
        del problem["target_positions"]
        explicit = run_problem(problem)
        self.assertEqual(synthetic["positions"], explicit["positions"])
        self.assertEqual(synthetic["history"], explicit["history"])

    def test_matching_initial_positions_converge_without_a_sweep(self):
        problem = copy.deepcopy(self.problem)
        problem["initial_positions"] = problem["target_positions"]
        result = run_problem(problem)
        self.assertEqual(result["status"], "converged")
        self.assertEqual(result["history"], [])
        self.assertEqual(result["final_mse"], 0)

    def test_three_dimensions_and_exact_unit_initial_distance(self):
        problem = copy.deepcopy(self.problem)
        problem.update(
            n_points=2, n_dimensions=3, bounds=[2.0, 2.0, 2.0],
            target_positions=[[0.0, 0.8], [0.0, 0.0], [0.0, 0.0]],
            initial_positions=[[0.0, 1.0], [0.0, 0.0], [0.0, 0.0]],
        )
        problem["solver"].update(max_iterations=1, inner_steps=30)
        result = run_problem(problem)
        self.assertLess(result["final_mse"], result["initial_mse"])
        self.assertEqual(len(result["positions"]), 3)
        distance_stage = result["history"][0]["stages"][3]
        self.assertLess(distance_stage["final_loss"], distance_stage["initial_loss"])

    def test_nonfinite_candidate_is_rejected_and_current_state_retained(self):
        initial = torch.tensor(self.problem["target_positions"], dtype=torch.float64)
        with patch("staged_reconstruction.reconstruct_sweep", return_value=(initial * float("nan"), [], {})):
            result = inverse_pass(
                [0.2, 0.3], [1.0, 2.0], n_points=3, n_dimensions=2,
                physical=self.physical, initial_positions=initial,
                settings=InverseSettings(max_iterations=1, inner_steps=1, backtracking_steps=2),
            )
        self.assertEqual(result["status"], "stalled")
        self.assertEqual(result["initial_mse"], result["final_mse"])
        self.assertFalse(result["history"][0]["accepted"])
        self.assertTrue(all("reason" in trial for trial in result["history"][0]["trials"]))
        self.assertEqual(result["positions"], initial.tolist())

    def test_single_point_and_invalid_inputs(self):
        result = inverse_pass(
            [1], [1], n_points=1, n_dimensions=2, physical=self.physical,
            settings=InverseSettings(max_iterations=1),
        )
        self.assertEqual(result["status"], "stalled")
        for kwargs in ({"delta_divisor": 0}, {"inner_steps": 0}, {"stage_steps": {"typo": 5}}):
            with self.assertRaises(ValueError):
                InverseSettings(**kwargs)
        with self.assertRaises(ValueError):
            inverse_pass([1, 2], [1], n_points=3, n_dimensions=2, physical=self.physical)
        with self.assertRaisesRegex(ValueError, "same position"):
            inverse_pass(
                [1], [1], n_points=2, n_dimensions=2, physical=self.physical,
                initial_positions=[[0.5, 0.5], [0.5, 0.5]],
            )


if __name__ == "__main__":
    unittest.main()
