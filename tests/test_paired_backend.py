"""Production backend selection, numerical equivalence and solver integration."""
import copy,json
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
import torch
from problem import PlasmonProblem
from tests.helpers import run_experiment
from checkpoint import recovery_fingerprint

ROOT=Path(__file__).resolve().parents[1]

class PairedBackendTests(unittest.TestCase):
    def setUp(self):
        self.config=json.loads((ROOT/'tests/fixtures/algorithm_100_best.json').read_text())
        self.previous=torch.get_num_threads();torch.set_num_threads(1)
    def tearDown(self):torch.set_num_threads(self.previous)

    def test_default_serialization_remains_compatible_and_backend_roundtrips(self):
        reference=PlasmonProblem.from_config(self.config['problem'])
        self.assertNotIn('spectrum_backend',reference.to_config())
        paired=PlasmonProblem.from_config({**self.config['problem'],'spectrum_backend':'paired'})
        self.assertEqual(PlasmonProblem.from_config(paired.to_config()).spectrum_backend,'paired')
        with self.assertRaisesRegex(ValueError,'spectrum_backend'):
            PlasmonProblem.from_config({**self.config['problem'],'spectrum_backend':'unknown'})
        bad={**self.config['problem'],'spectrum_backend':'paired','physical':{**self.config['problem']['physical'],'gamma':0}}
        with self.assertRaisesRegex(ValueError,'positive gamma'):PlasmonProblem.from_config(bad)

    def test_paired_spectrum_matches_reference_without_using_full_forward(self):
        config=copy.deepcopy(self.config['problem']);config.pop('frequency_range');config.pop('frequency_resolution')
        config['frequencies']=[.1,2.5,6.,10.,20.11,30.]
        original=PlasmonProblem.from_config(config)
        expected=original.spectrum(self.config['target_positions'])
        paired=PlasmonProblem.from_config({**config,'spectrum_backend':'paired'})
        with patch.object(paired,'forward',side_effect=AssertionError('reference forward called')):
            actual=paired.spectrum(self.config['target_positions'])
        np.testing.assert_allclose(actual,expected,rtol=2e-9,atol=2e-11)
        original.target_spectrum=tuple(expected);paired.target_spectrum=tuple(expected)
        for name,value in original.score_spectrum(actual).items():
            if isinstance(value,(int,float)):
                np.testing.assert_allclose(value,paired.score_spectrum(actual)[name],rtol=1e-10,atol=1e-12)

    def test_full_optimizer_reports_paired_backend_and_logs_passive_mse(self):
        config=copy.deepcopy(self.config)
        config['problem'].update(n_points=5,frequency_resolution=121,frequency_range=[.1,12.1],spectrum_backend='paired')
        p=PlasmonProblem.from_config(config['problem']);config['target_positions']=p.coordinates(p.sample(123)).tolist()
        config['solver']['pool_size']=8;config['solver']['run']['evaluation_budget']=12
        config['solver']['search'].update(num_starts=2,round_evaluation_budget=4,k=4)
        config['solver']['embedding']['dimensions']=2
        events=[];result=run_experiment(config,evaluation_callback=events.append)
        self.assertEqual(result['problem']['spectrum_backend'],'paired')
        self.assertEqual(result['objective_evaluations'],12);self.assertEqual(len(events),12)
        self.assertEqual(result['objective']['spectrum_mse_weight'],0)
        self.assertTrue(all('spectrum_mse' in e and 'incumbent_spectrum_mse' in e for e in events))
        np.testing.assert_allclose(result['spectrum_mse'],np.mean((np.array(result['best_spectrum'])-result['target_spectrum'])**2))
        self.assertEqual(result['effective_settings']['distance']['type'],'susceptibility')

    def test_backend_fingerprints_are_distinct_and_all_search_settings_match(self):
        fast=json.loads((ROOT/'tests/fixtures/algorithm_100_best_paired.json').read_text())
        expected=copy.deepcopy(self.config);expected['problem']['spectrum_backend']='paired'
        self.assertEqual(fast,expected)
        self.assertNotEqual(recovery_fingerprint(self.config),recovery_fingerprint(fast))

if __name__=='__main__':unittest.main()

class ReferenceChunkingTests(unittest.TestCase):
    def test_chunked_spectrum_preserves_order_and_matches_full_forward(self):
        import problem as problem_module
        config=json.loads((ROOT/'tests/fixtures/algorithm_sweep_100_base.json').read_text())
        physical=copy.deepcopy(config['problem']);physical.pop('frequency_range');physical.pop('frequency_resolution')
        physical['frequencies']=np.linspace(.1,30,75)[::-1].tolist()
        p=PlasmonProblem.from_config(physical)
        previous=torch.get_num_threads();torch.set_num_threads(1)
        try:
            with torch.no_grad():expected=np.array([r.first_eels for r in p.forward(config['target_positions']).frequency_results])
            with patch.object(problem_module,'forward_pass',wraps=problem_module.forward_pass) as full:actual=p.spectrum(config['target_positions'])
            self.assertEqual([len(c.args[1]) for c in full.call_args_list],[69,6])
            np.testing.assert_array_equal(actual,expected)
        finally:torch.set_num_threads(previous)
