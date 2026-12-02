"""Independent response/determinant identities and descriptor solver integration."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy.stats import wasserstein_distance
import torch

from distances import make_distance
from descriptor_distances import wasserstein_1d
from checkpoint import ForwardCheckpoint, checkpoint_forward_calls
from optimizer import create_optimizer
from descriptors import (
    transition_system, transition_response, descriptor, compressed_oscillators, UnstableDescriptorError,
)
from forward import susceptibility_from_eigensystem
from problem import PlasmonProblem


def problem(u0=30.0):
    config = json.loads((Path(__file__).resolve().parents[1] / "tests/fixtures/distance_dataset.json").read_text())["problem"]
    config.update(n_points=4, frequencies=[0.1, 1.0, 4.0])
    config["physical"]["u0"] = u0
    return PlasmonProblem.from_config(config)


class DescriptorPhysicsTests(unittest.TestCase):
    def test_transition_response_matches_forward_at_actual_fermi_occupations(self):
        p = problem()
        for temperature in (0.0, 300.0, 50000.0):
            physical = {**p.physical, "temperature": temperature}
            s = transition_system(p.coordinates(p.sample(17)), physical)
            for omega in (0.1, 1.0, 7.5):
                expected = susceptibility_from_eigensystem(
                    torch.from_numpy(s["energies"]), torch.from_numpy(s["vectors"]), omega,
                    **{k: physical[k] for k in ("gamma", "fermi_level", "boltzmann_constant", "temperature")},
                ).numpy()
                np.testing.assert_allclose(transition_response(s, complex(omega, physical["gamma"])),
                                           expected, rtol=1e-11, atol=1e-12)

    def test_fsum_bond_identity_has_correct_sign_and_charge_conservation(self):
        p = problem()
        s = transition_system(p.coordinates(p.sample(19)), p.physical)
        bond = s["H"] * s["rho"]
        np.fill_diagonal(bond, -bond.sum(axis=1))
        l = s["B"] @ s["B"].T
        np.testing.assert_allclose(l, bond, atol=1e-12)
        np.testing.assert_allclose(l @ np.ones(p.n_points), 0, atol=1e-12)
        np.testing.assert_allclose(transition_response(s, 1e8) * 1e16, 4 * l, rtol=1e-11, atol=1e-11)

    def test_casida_determinant_identity_includes_complex_broadening(self):
        p = problem()
        s = transition_system(p.coordinates(p.sample(11)), p.physical)
        signature, _ = descriptor(s, "casida")
        for z in (0.2 + 0.1j, 2 + 0.01j, 9 + 0.1j):
            lhs = np.linalg.det(np.eye(p.n_points) - s["V"] @ transition_response(s, z))
            rhs = np.prod(z*z - signature[:, 0]**2) / np.prod(z*z - s["delta"]**2)
            np.testing.assert_allclose(lhs, rhs, rtol=1e-10, atol=1e-10)

    def test_compression_preserves_fsum_and_one_bin_per_transition_is_exact(self):
        p = problem()
        s = transition_system(p.coordinates(p.sample(13)), p.physical)
        b, _ = compressed_oscillators(s, 3)
        np.testing.assert_allclose(b @ b.T, s["B"] @ s["B"].T, atol=1e-12)
        # Large bin count isolates this nondegenerate example's transitions.
        exact, _ = descriptor(s, "casida")
        compressed, _ = descriptor(s, "compressed_casida", bins=100000)
        np.testing.assert_allclose(exact[:, 0], compressed[:, 0], rtol=1e-10, atol=1e-10)

    def test_instability_is_reported_without_clipping(self):
        s = {"V": -np.eye(2), "B": np.eye(2), "delta": np.ones(2)}
        for kind in ("casida", "fsum"):
            with self.assertRaises(UnstableDescriptorError) as caught:
                descriptor(s, kind)
            self.assertEqual(caught.exception.diagnostics["negative_modes"], 2)


class DescriptorDistanceTests(unittest.TestCase):
    def test_wasserstein_unequal_counts_weights_and_metric_properties(self):
        rng = np.random.default_rng(14)
        a, b, c = [np.column_stack((rng.normal(size=n), rng.uniform(size=n))) for n in (3, 7, 11)]
        expected = wasserstein_distance(a[:, 0], b[:, 0], a[:, 1], b[:, 1])
        self.assertAlmostEqual(wasserstein_1d(a, b), expected, places=13)
        self.assertEqual(wasserstein_1d(a, a), 0)
        self.assertAlmostEqual(wasserstein_1d(a, b), wasserstein_1d(b, a))
        self.assertLessEqual(wasserstein_1d(a, c), wasserstein_1d(a, b) + wasserstein_1d(b, c) + 1e-14)
        for invalid in ([], [[1, -1]], [[1, 0]], [[float("nan"), 1]], [[1+1j, 1]]):
            with self.assertRaises(ValueError):
                wasserstein_1d(a, invalid)

    def test_all_descriptors_are_particle_permutation_invariant_and_cached(self):
        p = problem()
        candidate = p.coordinates(p.sample(3)).numpy()
        for kind in ("casida", "compressed_casida", "fsum", "bare_transitions", "coulomb_eigenvalues"):
            with self.subTest(kind=kind):
                metric = make_distance(p, {"type": kind})
                a = metric.signature(candidate)
                self.assertIs(a, metric.signature(candidate[:, ::-1].copy()))
                self.assertEqual(metric(candidate, candidate[:, ::-1].copy()), 0)
                self.assertEqual(metric.signature_evaluations, 1)
                self.assertEqual(metric.diagnostics()["distance_calls"], 1)
                self.assertGreater(metric.diagnostics()["signature_seconds"], 0)

    def test_descriptor_checkpoint_replay_matches_search(self):
        with tempfile.TemporaryDirectory() as directory:
            def run(name, recover=None, stop=None):
                p = problem()
                p.target_spectrum = (0.0,) * len(p.frequencies)
                cache = ForwardCheckpoint(Path(directory) / name, "identity", recover)
                with checkpoint_forward_calls(cache):
                    optimizer = create_optimizer(p, pool_size=8, distance={"type": "casida"},
                                                 run={"seed": 7, "evaluation_budget": 12},
                                                 search={"num_starts": 2, "round_evaluation_budget": 4,
                                                         "retain_global_best": True})
                    while not optimizer.is_done:
                        request = optimizer.ask()
                        optimizer.tell(request, p.evaluate(request.value))
                        if optimizer.num_tell == stop:
                            break
                    result = optimizer.result()
                return result, cache.stats
            full, _ = run("full.sqlite3")
            run("partial.sqlite3", stop=4)
            resumed, stats = run("resumed.sqlite3", Path(directory) / "partial.sqlite3")
            self.assertEqual(full.best_objective_history, resumed.best_objective_history)
            self.assertGreater(stats["signature_restored"], 0)


if __name__ == "__main__":
    unittest.main()
