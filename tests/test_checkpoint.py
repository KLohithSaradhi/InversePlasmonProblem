import tempfile
from pathlib import Path
import unittest

import numpy as np

from FastMapSolver.checkpoint import ForwardCheckpoint, checkpoint_forward_calls
from FastMapSolver import create_optimizer
from tests.test_fastmap_sampling import problem
from problems.plasmon.problem import PlasmonProblem


class ForwardCheckpointTests(unittest.TestCase):
    def test_committed_arrays_survive_reopen_and_backup_recovery(self):
        with tempfile.TemporaryDirectory() as directory:
            original = Path(directory)/'original.sqlite3'
            cache = ForwardCheckpoint(original, 'same-inputs')
            array = np.array([[1+2j, 3-4j]])
            np.testing.assert_array_equal(cache.get('signature', 'sites', lambda: array), array)
            # Recover while the original connection still has its WAL open.
            recovered = ForwardCheckpoint(Path(directory)/'recovered.sqlite3', 'same-inputs', original)
            def forbidden():
                self.fail('A restored computation must not be run again')
            np.testing.assert_array_equal(recovered.get('signature', 'sites', forbidden), array)
            self.assertEqual(recovered.stats['signature_restored'], 1)
            recovered.get('objective', 'extra', lambda: 2.5)
            recovered.close()
            # Reopening must keep newly computed values, rather than recopying the old database.
            self.assertEqual(float(recovered.get('objective', 'extra', forbidden)), 2.5)
            recovered.close()
            cache.close()

    def test_failure_is_not_committed_and_mismatched_recovery_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory)/'source.sqlite3'
            cache = ForwardCheckpoint(source, 'original')
            def fail():
                raise RuntimeError('interrupted calculation')
            with self.assertRaises(RuntimeError):
                cache.get('objective', 'x', fail)
            self.assertEqual(float(cache.get('objective', 'x', lambda: 1.5)), 1.5)
            cache.close()
            wrong = ForwardCheckpoint(Path(directory)/'wrong.sqlite3', 'changed', source)
            with self.assertRaisesRegex(ValueError, 'differ'):
                wrong.get('objective', 'x', lambda: self.fail('Must reject first'))
            wrong.close()

    def test_interruption_and_replay_match_uninterrupted_search_for_both_distances(self):
        for distance in (None, {'type':'downsampled_spectrum','fraction':0.5}):
            with self.subTest(distance=distance), tempfile.TemporaryDirectory() as directory:
                def run(name, recover=None, stop=None):
                    p = problem()
                    p.target_spectrum = (0.0,)*len(p.frequencies)
                    cache = ForwardCheckpoint(Path(directory)/name, 'same-config', recover)
                    with checkpoint_forward_calls(cache):
                        optimizer = create_optimizer(
                            p, pool_size=8, distance=distance,
                            run={'seed':7,'evaluation_budget':12},
                            search={'num_starts':2,'round_evaluation_budget':4,'retain_global_best':True},
                        )
                        while not optimizer.is_done:
                            request = optimizer.ask()
                            optimizer.tell(request, p.evaluate(request.value))
                            if stop is not None and optimizer.num_tell == stop:
                                break
                        result = optimizer.result()
                    return result, cache.stats
                original_method = PlasmonProblem.evaluate
                uninterrupted, _ = run('uninterrupted.sqlite3')
                _, partial = run('partial.sqlite3', stop=5)
                resumed, restored = run('resumed.sqlite3', recover=Path(directory)/'partial.sqlite3')
                self.assertIs(PlasmonProblem.evaluate, original_method)
                self.assertEqual(resumed.evaluations, 12)
                self.assertEqual(resumed.best_objective_history, uninterrupted.best_objective_history)
                self.assertEqual(resumed.diagnostics['evaluation_history'], uninterrupted.diagnostics['evaluation_history'])
                np.testing.assert_array_equal(resumed.best_candidate, uninterrupted.best_candidate)
                self.assertEqual(partial['objective_computed'], 5)
                self.assertEqual(restored['objective_restored'], 5)
                self.assertEqual(restored['objective_computed'], 7)
                self.assertGreater(restored['signature_restored'], 0)

    def test_context_restores_methods_after_error(self):
        with tempfile.TemporaryDirectory() as directory:
            original = PlasmonProblem.evaluate
            with self.assertRaises(RuntimeError):
                with checkpoint_forward_calls(ForwardCheckpoint(Path(directory)/'cache.sqlite3','inputs')):
                    raise RuntimeError('stop')
            self.assertIs(PlasmonProblem.evaluate, original)


if __name__ == '__main__':
    unittest.main()
