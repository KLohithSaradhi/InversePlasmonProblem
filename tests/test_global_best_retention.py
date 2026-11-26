"""Exercise shared incumbent retention through the grid-specific adapter."""
import unittest

import numpy as np

from FastMapSolver import create_optimizer
from FastMapSolver.optimizer import _load_fastmap
from tests.test_fastmap_sampling import problem


class GlobalBestGridTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fastmap = _load_fastmap()

    def test_retention_and_child_progress_for_both_metrics_and_pool_modes(self):
        for mode in ('reuse', 'refit'):
            for update in ('replace_all', 'retain_elites'):
                for distance in (None, {'type': 'downsampled_spectrum', 'fraction': 0.5}):
                    with self.subTest(mode=mode, update=update, distance=distance):
                        optimizer = create_optimizer(
                            problem(), pool_size=12, distance=distance,
                            run={'seed': 4, 'evaluation_budget': 24},
                            search={'num_starts': 3, 'round_evaluation_budget': 6,
                                    'embedding_mode': mode, 'pool_update': update,
                                    'retain_global_best': True, 'elite_count': 0.5,
                                    'k': 1, 'neighbor_attempts': 1},
                        )
                        observed = []

                        def objective(candidate):
                            observed.append(optimizer.sampler.codec.encode(candidate))
                            # Keep the first evaluated candidate as the incumbent,
                            # even when later terminals tie with one another.
                            return 0.0 if len(observed) == 1 else 1.0

                        result = optimizer.minimize(objective)
                        self.assertEqual(result.evaluations, 24)
                        self.assertEqual(len(set(observed)), 24)
                        self.assertTrue(result.diagnostics['effective_settings']['search']['retain_global_best'])
                        history = result.diagnostics['round_history']
                        self.assertGreater(len(history), 2)
                        for record in history[1:]:
                            best = record['global_best_index_at_start']
                            self.assertEqual(best, result.best_index)
                            self.assertEqual(record['start_indices'][0], best)
                            self.assertIn(best, record['pool_indices'])
                            self.assertIn(best, record['elite_indices'])
                            self.assertTrue(set(record['start_indices']) & set(record['child_indices']))
                            self.assertEqual(len(record['pool_indices']), 12)
                            self.assertEqual(len(set(record['start_indices'])), 3)
                        self.assertEqual(sum(row['evaluations'] for row in history), 24)
                        self.assertEqual(result.diagnostics['distance']['signature_evaluations'], len(optimizer.candidates))
                        # Elite selection is inherited from FastMapBBO, rather
                        # than reimplemented in the problem-specific adapter.
                        self.assertIs(optimizer._elite_records.__func__,
                                      self.fastmap.HierarchicalLocalSearchOptimizer._elite_records)

    def test_finite_grid_partial_pool_and_archive_drain_still_terminate(self):
        optimizer = create_optimizer(
            problem(n_points=1, bounds=(0.3,)), pool_size=3,
            run={'seed': 7, 'evaluation_budget': 20},
            search={'num_starts': 2, 'round_evaluation_budget': 2,
                    'pool_update': 'replace_all', 'retain_global_best': True},
        )
        result = optimizer.minimize(lambda candidate: float(np.sum(candidate)))
        self.assertEqual(result.evaluations, 4)
        self.assertEqual(result.diagnostics['stop_reason'], 'grid_space_exhausted')
        for record in result.diagnostics['round_history'][1:]:
            self.assertEqual(record['start_indices'][0], record['global_best_index_at_start'])
            self.assertTrue(set(record['start_indices']) & set(record['child_indices']))
            self.assertEqual(len(record['pool_indices']), 3)


if __name__ == '__main__':
    unittest.main()
