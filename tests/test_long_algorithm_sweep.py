"""Dense-spectrum memory equivalence and durable sweep recovery invariants."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from problem import PlasmonProblem
import problem as problem_module
from explore.fastmap_distance.algorithm_sweep import build_trial,validate_plan,preflight
from explore.fastmap_distance.long_algorithm_sweep import LongSweep,acquire_lock,verify_manifest

ROOT=Path(__file__).resolve().parents[1]


class LongSweepTests(unittest.TestCase):
    def test_100_electron_plan_changes_only_size_and_fixed_target(self):
        old=json.loads((ROOT/'tests/fixtures/algorithm_sweep_base.json').read_text())
        new=json.loads((ROOT/'tests/fixtures/algorithm_sweep_100_base.json').read_text())
        expected=json.loads(json.dumps(old));expected['problem']['n_points']=100
        problem=PlasmonProblem.from_config(expected['problem'])
        expected['target_positions']=problem.coordinates(problem.sample(123)).tolist()
        self.assertEqual(new,expected)
        plan=json.loads((ROOT/'tests/fixtures/algorithm_sweep_100.json').read_text())
        previous=json.loads((ROOT/'tests/fixtures/algorithm_sweep.json').read_text())
        for key in ('variants','screening','confirmation','distance','final_validation_frequency_count','seed'):
            self.assertEqual(plan[key],previous[key])
        validate_plan(plan,new);preflight(plan,new)
        for v in plan['variants']:
            config=build_trial(new,plan,v,42,'screening')
            self.assertEqual(config['problem'],new['problem'])
            self.assertEqual(config['target_positions'],new['target_positions'])

    def test_chunked_spectrum_matches_full_100_electron_forward_exactly(self):
        base=json.loads((ROOT/'tests/fixtures/algorithm_sweep_100_base.json').read_text())
        config=base['problem'];config.pop('frequency_range');config.pop('frequency_resolution')
        config['frequencies']=np.linspace(.1,30,75)[::-1].tolist()
        problem=PlasmonProblem.from_config(config)
        original=torch.get_num_threads();torch.set_num_threads(1)
        try:
            with torch.no_grad():result=problem.forward(base['target_positions'])
            expected=np.array([r.first_eels for r in result.frequency_results]);del result
            with patch.object(problem_module,'forward_pass',wraps=problem_module.forward_pass) as forward:
                actual=problem.spectrum(base['target_positions'])
            self.assertEqual([len(c.args[1]) for c in forward.call_args_list],[69,6])
            np.testing.assert_array_equal(actual,expected)
        finally:torch.set_num_threads(original)

    def test_duplicate_coordinator_lock_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)/'sweep'
            with acquire_lock(root):
                with self.assertRaisesRegex(RuntimeError,'already holds'):acquire_lock(root)
            with acquire_lock(root):pass

    def test_partial_trial_is_archived_and_checkpoint_is_recoverable(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);trial=root/'trials'/'trial1';trial.mkdir(parents=True)
            (trial/'checkpoint.sqlite3').write_bytes(b'preserved fixture')
            (root/'logs').mkdir();(root/'timing_events').mkdir()
            (root/'logs/trial1.log').write_text('original log')
            sweep=LongSweep.__new__(LongSweep);sweep.root=root
            job={'name':'trial1','output':str(trial),'status':'running','pid':99}
            sweep.prepare_attempt(job)
            self.assertFalse(trial.exists());self.assertEqual(job['status'],'pending')
            self.assertEqual((Path(job['recover_from'])/'checkpoint.sqlite3').read_bytes(),b'preserved fixture')
            self.assertTrue((root/'attempts/trial1/attempt_001/trial1.log').exists())
            self.assertNotIn('pid',job)

    def test_runtime_manifest_rejects_modified_code(self):
        import hashlib
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);(root/'module.py').write_text('original')
            (root/'frozen_manifest.json').write_text(json.dumps({'module.py':hashlib.sha256(b'original').hexdigest()}))
            verify_manifest(root);(root/'module.py').write_text('changed')
            with self.assertRaisesRegex(ValueError,'modified'):verify_manifest(root)


if __name__=='__main__':unittest.main()
