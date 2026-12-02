"""Configuration isolation, actual schema validation and held-out selection."""
import json
from pathlib import Path
import unittest

from explore.fastmap_distance.algorithm_sweep import build_trial, merged, preflight, select_challengers, validate_plan


ROOT=Path(__file__).resolve().parents[1]


class AlgorithmSweepTests(unittest.TestCase):
    def setUp(self):
        self.plan=json.loads((ROOT/'tests/fixtures/algorithm_sweep.json').read_text())
        self.base=json.loads((ROOT/self.plan['base_config']).read_text())

    def test_every_variant_preserves_physics_objective_and_distance(self):
        original=json.loads(json.dumps(self.base))
        for variant in self.plan['variants']:
            trial=build_trial(self.base,self.plan,variant,42,'screening')
            self.assertEqual(trial['problem'],original['problem'])
            self.assertEqual(trial['target_positions'],original['target_positions'])
            self.assertEqual(trial['solver']['distance'],{'type':'susceptibility'})
            self.assertEqual(trial['solver']['run']['evaluation_budget'],128)
        self.assertEqual(self.base,original)
        validate_plan(self.plan,self.base)
        preflight(self.plan,self.base)

    def test_selection_uses_peak_loss_ignoring_opposite_mse_ranking(self):
        rows=[{'variant':name,'seed':seed,'status':'complete','peak_loss':loss,'analysis_mse':mse}
              for name,loss,mse in [('baseline',.3,.1),('good',.1,99),('worse',.2,.001)] for seed in (1,2,3)]
        selected,_=select_challengers(rows,[1,2,3],1)
        self.assertEqual(selected,['baseline','good'])
        rows.append({'variant':'partial','seed':1,'status':'complete','peak_loss':0,'analysis_mse':0})
        self.assertEqual(select_challengers(rows,[1,2,3],1)[0],['baseline','good'])

    def test_confirmation_seeds_are_disjoint_and_overrides_cannot_change_objective(self):
        self.plan['confirmation']['seeds']=[42]
        with self.assertRaisesRegex(ValueError,'held out'):
            validate_plan(self.plan,self.base)
        self.plan['confirmation']['seeds']=[45]
        self.plan['variants'][1]['overrides']={'problem':{'objective':{'type':'mse'}}}
        with self.assertRaisesRegex(ValueError,'algorithm settings only'):
            validate_plan(self.plan,self.base)

    def test_failed_or_incomplete_baseline_blocks_confirmation(self):
        rows=[{'variant':'baseline','seed':1,'status':'complete','peak_loss':.3}]
        with self.assertRaisesRegex(ValueError,'baseline seed block'):
            select_challengers(rows,[1,2],1)


if __name__=='__main__':
    unittest.main()
