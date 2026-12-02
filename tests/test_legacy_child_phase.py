"""Retired subprocess coordinator regression, pending retirement approval."""
import unittest, tempfile, time, sys, io
from pathlib import Path
from contextlib import redirect_stdout
from explore.fastmap_distance.descriptor_suite import child_phase

class LegacyPhaseTests(unittest.TestCase):
    def test_runtime_cap_interrupts_child_and_preserves_phase_status(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "logs").mkdir()
            state = {"phases": []}
            with redirect_stdout(io.StringIO()):
                completed = child_phase(root, state, "bounded", [sys.executable, "-c", "import time; time.sleep(20)"],
                                        time.monotonic() + .15)
            self.assertFalse(completed)
            self.assertEqual(state["phases"][0]["status"], "runtime_cap")
            self.assertLess(state["phases"][0]["seconds"], 5)
            self.assertTrue((root / "logs/bounded.log").exists())

