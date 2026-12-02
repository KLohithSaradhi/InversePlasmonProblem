"""Check effective round allocations, including the historical pilot default."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from artifacts import merged
from experiment import FixedEvaluationTrial


ROOT = Path(__file__).resolve().parents[1]


class FixedEvaluationSettingsTests(unittest.TestCase):
    def test_effective_round_budgets_and_start_quotas(self):
        previous = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            for filename, pool, starts, round_budget, quota in [
                    ('bare_transitions_d16_1000.json', 32, 4, 16, 4),
                    ('bare_transitions_d16_starts8_round64_1000.json', 64, 8, 64, 8),
                    ('fastmap_freq5_starts10_plan.json', 32, 10, 40, 4),
                    ('fastmap_freq5_starts10_halfswap_plan.json', 32, 10, 40, 4)]:
                with self.subTest(filename=filename), tempfile.TemporaryDirectory() as temporary:
                    plan = json.loads((ROOT / 'tests/fixtures' / filename).read_text())
                    base = json.loads((ROOT / plan['base_config']).read_text())
                    base = merged(base, {'solver': plan.get('solver_overrides', {})})
                    root = Path(temporary)
                    case = root / 'case.npz'
                    np.savez(case, positions=np.asarray(base['target_positions']),
                        spectrum=np.ones(plan['true_frequency_count']))
                    trial = FixedEvaluationTrial(plan, base,
                        case,
                        10, plan['dimensions'][0], 43, root / 'trial', root, 'bare_transitions')
                    try:
                        self.assertEqual(len(trial.optimizer.candidates), pool)
                        search = trial.optimizer.config.search
                        self.assertEqual(search.num_starts, starts)
                        self.assertEqual(search.round_evaluation_budget, round_budget)
                        trial.optimizer.ask()
                        self.assertEqual(trial.optimizer._state.quotas, [quota] * starts)
                        self.assertEqual(search.elite_count, 1.0)
                        self.assertEqual(trial.problem.objective['type'], 'peaks')
                        saved = json.loads((root / 'trial/config.json').read_text())
                        self.assertEqual(saved['solver']['search']['round_evaluation_budget'], round_budget)
                    finally:
                        trial.events.close()
                        trial.proposals.close()
                        trial.db.close()
        finally:
            torch.set_num_threads(previous)


if __name__ == '__main__':
    unittest.main()
