from contextlib import redirect_stderr, redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from FastMapSolver.run_io import execute_run


class RunDirectoryTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.source = self.root / "experiment.json"
        self.source.write_bytes(b'\n{ "problem": {}, "solver": {"run": {"seed": 7}} }\n')
        self.external = self.root / "external" / "__init__.py"
        self.external.parent.mkdir()
        self.external.write_text('"""test dependency"""\n')
        self.events = [
            {"evaluation": i + 1, "candidate_index": i, "loss": value,
             "best_objective": min([3.0, 4.0, 1.0][:i + 1]), "round": 1, "phase": "local_search"}
            for i, value in enumerate([3.0, 4.0, 1.0])
        ]

    def fake_experiment(self, config, *, fastmap_source=None, evaluation_callback=None):
        for row in self.events:
            evaluation_callback(row)
        return {
            "problem": {"n_points": 1}, "target_positions": [[0.0]], "torch_threads": 1,
            "effective_settings": {"embedding": {"dimensions": 3, "threshold": 0.0}},
            "stop_reason": "evaluation_budget", "objective_evaluations": 3,
            "best_objective": 1.0, "spectrum_rmse": 1.0, "timing_seconds": {"search": 0.1},
            "diagnostics": {
                "evaluation_history": self.events, "susceptibility_distance": {"signature_evaluations": 5},
                "external_fastmap_module": str(self.external),
            },
        }

    def execute(self, **kwargs):
        with patch("FastMapSolver.__main__.run_experiment", side_effect=self.fake_experiment), \
             patch("FastMapSolver.run_io._provenance", return_value={"source_sha256": {}}), \
             redirect_stdout(io.StringIO()):
            return execute_run(self.source, make_plot=False, **kwargs)

    def test_self_contained_snapshot_progress_and_effective_defaults(self):
        folder = self.execute(output_dir=self.root / "outputs" / "run_a")
        self.assertEqual((folder / "config.json").read_bytes(), self.source.read_bytes())
        metadata = json.loads((folder / "metadata.json").read_text())
        self.assertEqual(metadata["status"], "complete")
        self.assertEqual(metadata["config_sha256"], hashlib.sha256(self.source.read_bytes()).hexdigest())
        self.assertEqual(metadata["logged_objective_evaluations"], 3)
        self.assertEqual(metadata["objective_evaluations"], 3)
        self.assertEqual(metadata["signature_evaluations"], 5)
        effective = json.loads((folder / "resolved_config.json").read_text())
        self.assertEqual(effective["solver"]["embedding"]["threshold"], 0.0)
        rows = [json.loads(line) for line in (folder / "evaluations.jsonl").read_text().splitlines()]
        self.assertEqual([row["loss"] for row in rows], [3.0, 4.0, 1.0])
        self.assertTrue(all("elapsed_seconds" in row for row in rows))
        self.assertIn("evaluation=3", (folder / "run.log").read_text())
        self.assertTrue((folder / "loss_history.csv").is_file())
        # Editing the source config cannot change the archived copy.
        self.source.write_text('{}')
        self.assertNotEqual((folder / "config.json").read_bytes(), self.source.read_bytes())
        self.assertIn("results.json", metadata["artifacts"])

    def test_existing_directory_is_never_overwritten_and_default_names_are_unique(self):
        folder = self.execute(output_dir=self.root / "run_a")
        saved = (folder / "run.log").read_bytes()
        with self.assertRaises(FileExistsError):
            self.execute(output_dir=folder)
        self.assertEqual((folder / "run.log").read_bytes(), saved)
        first = self.execute(outputs_root=self.root / "outputs", name="trial")
        second = self.execute(outputs_root=self.root / "outputs", name="trial")
        self.assertNotEqual(first, second)
        self.assertTrue(first.name.startswith("run_trial_"))

    def test_failures_keep_config_traceback_and_partial_progress(self):
        def fail(config, *, fastmap_source=None, evaluation_callback=None):
            evaluation_callback(self.events[0])
            raise ValueError("intentional failure")

        folder = self.root / "run_failed"
        with patch("FastMapSolver.__main__.run_experiment", side_effect=fail), \
             patch("FastMapSolver.run_io._provenance", return_value={}), \
             redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()), \
             self.assertRaisesRegex(ValueError, "intentional failure"):
            execute_run(self.source, output_dir=folder, make_plot=False)
        metadata = json.loads((folder / "metadata.json").read_text())
        self.assertEqual(metadata["status"], "failed")
        self.assertEqual(metadata["error_type"], "ValueError")
        self.assertEqual(metadata["logged_objective_evaluations"], 1)
        self.assertIn("Traceback", (folder / "run.log").read_text())
        self.assertFalse((folder / "results.json").exists())
        self.assertEqual((folder / "config.json").read_bytes(), self.source.read_bytes())


if __name__ == "__main__":
    unittest.main()
