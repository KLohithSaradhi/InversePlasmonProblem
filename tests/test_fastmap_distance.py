import copy
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import torch

from FastMapSolver import GridConfigurationCodec, SusceptibilityDistance
from FastMapSolver import distance as distance_module
from problems.plasmon.problem import PlasmonProblem


ROOT = Path(__file__).resolve().parents[1]


class FastMapDistanceTests(unittest.TestCase):
    def setUp(self):
        config = json.loads((ROOT / "runs/distance_dataset.json").read_text())["problem"]
        config.update(n_points=3, frequencies=[0.7, 0.1, 1.5])
        config.pop("frequency_range")
        config.pop("frequency_resolution")
        self.problem = PlasmonProblem.from_config(config)

    def test_occupancy_codec_roundtrip_and_relabeling(self):
        codec = GridConfigurationCodec(self.problem)
        candidate = self.problem.sample(42)
        key = codec.encode(candidate)
        self.assertEqual(key, tuple(sorted(key)))
        self.assertEqual(codec.encode(codec.decode(key)), key)
        permuted = candidate.reshape(2, 3)[:, [2, 0, 1]]
        self.assertEqual(codec.encode(permuted), key)
        for invalid in ([0, 0, 1], [-1, 0, 1], [0, 1, 441], [0.0, 1.0, 2.0]):
            with self.assertRaises(ValueError):
                codec.decode(invalid)

    def test_signature_matches_first_forward_frequency_without_sweep(self):
        distance = SusceptibilityDistance(self.problem)
        candidate = self.problem.sample(3)
        canonical = distance.codec.decode(distance.codec.encode(candidate))
        with torch.no_grad():
            expected = self.problem.forward(canonical).frequency_results[0].susceptibility.numpy()
        with patch.object(distance_module, "susceptibility_from_eigensystem", wraps=distance_module.susceptibility_from_eigensystem) as response:
            actual = distance.signature(candidate)
            self.assertEqual(response.call_count, 1)
            self.assertEqual(response.call_args.args[2], 0.7)
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
        self.assertFalse(actual.flags.writeable)

    def test_canonical_cache_and_input_configuration_snapshot(self):
        distance = SusceptibilityDistance(self.problem)
        candidate = self.problem.sample(5).reshape(2, 3)
        a = distance.signature(candidate)
        b = distance.signature(candidate[:, ::-1].copy())
        self.assertIs(a, b)
        self.assertEqual(distance(candidate, candidate[:, ::-1].copy()), 0)
        self.assertEqual(distance.diagnostics()["signature_evaluations"], 1)
        self.assertGreater(distance.diagnostics()["cache_hits"], 0)
        self.problem.physical["gamma"] = 99
        self.assertEqual(distance.problem.physical["gamma"], 0.01)

    def test_complex_frobenius_distance_properties(self):
        distance = SusceptibilityDistance(self.problem)
        a = np.zeros((3, 3), dtype=np.complex128)
        b, c = a.copy(), a.copy()
        b[0, 0], c[0, 0] = 1j, 2 + 2j
        self.assertEqual(distance.between_signatures(a, b), 1)
        self.assertEqual(distance.between_signatures(a, a), 0)
        self.assertEqual(distance.between_signatures(a, b), distance.between_signatures(b, a))
        self.assertLessEqual(distance.between_signatures(a, c), distance.between_signatures(a, b) + distance.between_signatures(b, c))
        with self.assertRaises(ValueError):
            distance.between_signatures(a[:2], b)
        with self.assertRaises(ValueError):
            distance.between_signatures(a * np.nan, b)

    def test_explicit_zero_frequency_and_grid_requirement(self):
        distance = SusceptibilityDistance(self.problem, frequency=0)
        self.assertTrue(np.isfinite(distance.signature(self.problem.sample(4))).all())
        config = copy.deepcopy(self.problem.to_config())
        config["grid_spacing"] = None
        with self.assertRaises(ValueError):
            SusceptibilityDistance(PlasmonProblem.from_config(config))
        with self.assertRaises(ValueError):
            SusceptibilityDistance(self.problem, frequency=-1)


if __name__ == "__main__":
    unittest.main()
