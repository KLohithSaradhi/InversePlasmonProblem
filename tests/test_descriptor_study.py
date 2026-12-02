"""Small end-to-end study and failure/timeout artifact checks."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
import time
import unittest

import numpy as np

from study.dataset import generate_dataset
from study.descriptor_study import peak_scores, run_offline


class DescriptorStudyTests(unittest.TestCase):
    def test_symmetric_peak_metric_penalizes_extra_predictions(self):
        exact = peak_scores([1, 2], [1, 2], [0, 5])
        extra = peak_scores([1, 2], [1, 2, 3, 4], [0, 5])
        self.assertEqual(exact["symmetric_assignment_error"], 0)
        self.assertEqual(extra["directed_top4_error"], 0)
        self.assertGreater(extra["symmetric_assignment_error"], 0)
        self.assertEqual(peak_scores([1], [], [0, 5])["symmetric_assignment_error"], 1)

    def test_small_offline_study_saves_disjoint_split_distances_timings_and_checks(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            problem = {"n_points": 4, "n_dimensions": 2, "bounds": [1., 1.], "grid_spacing": .2,
                       "frequencies": [.1, 1., 4.],
                       "physical": {"q": 1., "electron_charge": 1., "epsilon_b": 2., "u0": 20.,
                                    "gamma": .05, "fermi_level": 0., "boltzmann_constant": 8.617333262e-5,
                                    "temperature": 300.}}
            dataset = root / "data"
            generate_dataset({"n_configurations": 16, "seed": 51, "problem": problem}, dataset, progress=None)
            output = root / "study"
            with redirect_stdout(io.StringIO()):
                run_offline({"seed": 54, "dataset": str(dataset), "heldout_fraction": .75,
                             "development_pairs": 20, "bootstrap_repetitions": 3,
                             "validation_configurations": 2, "validation_frequency_range": [.1, 5.],
                             "validation_frequency_count": 41}, output)
            split = json.loads((output / "split.json").read_text())["split"]
            with np.load(output / "heldout_reference_distances.npz") as values:
                self.assertTrue(all(split[i] == "heldout" for i in values["left"]))
                self.assertTrue(all(split[i] == "heldout" for i in values["right"]))
            with np.load(output / "development_reference_distances.npz") as values:
                self.assertTrue(all(split[i] == "development" for i in values["left"]))
            for filename in ("correlations.csv", "bootstrap_intervals.csv", "neighbors.csv", "physics_checks.csv",
                             "signature_timings.csv", "repeated_signature_timings.csv", "peak_scores.csv",
                             "fine_band_correlations.csv", "computation_events.jsonl", "conditional_correlations.csv"):
                self.assertTrue((output / filename).is_file(), filename)
            checks = (output / "physics_checks.csv").read_text()
            self.assertIn("response_relative_error", checks)



if __name__ == "__main__":
    unittest.main()
