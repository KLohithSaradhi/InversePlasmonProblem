"""Shared runner contracts: budgets, selection, recovery and portable inputs."""
from copy import deepcopy
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch
from configuration import normalize
from execution import run, sweep, forward_run
from artifacts import write_json
from problem import PlasmonProblem
from random_search import solve as random_solve

ROOT=Path(__file__).resolve().parents[1]

class SharedRunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous=torch.get_num_threads();torch.set_num_threads(1)
    @classmethod
    def tearDownClass(cls):torch.set_num_threads(cls.previous)
    def config(self,method='fastmap'):
        cfg=json.loads((ROOT/'configs/smoke_fastmap.json').read_text())
        cfg['solver']['type']=method
        cfg['run'].update(evaluation_budget=4,record_embeddings=False)
        return cfg
    def test_rejects_ambiguous_budget_and_target_inputs(self):
        cfg=self.config();cfg['solver']['run']={'seed':1}
        with self.assertRaisesRegex(ValueError,'top-level'):normalize(cfg)
        cfg=self.config();cfg['target_seed']=1
        with self.assertRaisesRegex(ValueError,'exactly one'):normalize(cfg)
        cfg=self.config();cfg['run']['evaluation_budget']=True
        with self.assertRaises(ValueError):normalize(cfg)
        cfg=self.config();cfg['run']['seeds']=[1,1]
        with self.assertRaises(ValueError):normalize(cfg)
    def test_staged_preserves_mse_iteration_contract(self):
        cfg=json.loads((ROOT/'configs/smoke_staged.json').read_text())
        self.assertEqual(normalize(cfg)['run']['iteration_budget'],1)
        cfg['problem']['objective']={'type':'peaks'}
        with self.assertRaisesRegex(ValueError,'MSE'):normalize(cfg)
    def test_unique_random_search_exhausts_tiny_grid(self):
        cfg=self.config('random_search');cfg['problem'].update(n_points=1,n_dimensions=1,bounds=[1.],grid_spacing=1.,frequencies=[.1,1.])
        cfg['target_positions']=[[0.]];cfg['problem']['objective']={'type':'mse'}
        p=PlasmonProblem.from_config(cfg['problem']);p.target_spectrum=tuple(p.spectrum([[0.]]))
        result=random_solve(p,evaluation_budget=10,seed=4)
        self.assertEqual(result.evaluations,2)
        with tempfile.TemporaryDirectory() as temp:
            root=run(cfg,Path(temp)/'random');result=json.loads((root/'seed_42/trial/results.json').read_text())
            self.assertEqual(result['budgeted_evaluations'],2);self.assertEqual(result['status'],'search_exhausted')
    def test_fastmap_and_random_share_loss_logging_and_saved_plots(self):
        with tempfile.TemporaryDirectory() as temp:
            for method in ['fastmap','random_search']:
                root=run(self.config(method),Path(temp)/method);folder=root/'seed_42/trial'
                rows=[json.loads(line) for line in (folder/'evaluations.jsonl').read_text().splitlines()]
                self.assertEqual(len(rows),4);self.assertEqual(len({tuple(r['sites']) for r in rows}),4)
                result=json.loads((folder/'results.json').read_text())
                self.assertEqual(result['best_objective'],min(r['objective'] for r in rows))
                self.assertTrue(all('spectrum_mse' in row for row in rows))
                self.assertTrue((folder/'summary.png').exists())
                self.assertTrue((root/'seed_42/computation_events.jsonl').exists())
                with sqlite3.connect(folder/'evaluations.sqlite3') as db:self.assertEqual(db.execute('SELECT count(*) FROM evaluations').fetchone()[0],4)
    def test_resume_skips_complete_and_replays_interrupted_cache(self):
        cfg=self.config();cfg['run']['record_embeddings']=True
        with tempfile.TemporaryDirectory() as temp:
            root=run(cfg,Path(temp)/'run');folder=root/'seed_42'
            saved=(folder/'trial/evaluations.jsonl').read_bytes()
            run(cfg,resume=root)
            self.assertEqual((folder/'trial/evaluations.jsonl').read_bytes(),saved)
            state=json.loads((folder/'run.json').read_text());state['status']='interrupted';write_json(folder/'run.json',state)
            original=PlasmonProblem.spectrum
            calls=[]
            def track(problem,positions):calls.append(1);return original(problem,positions)
            with patch.object(PlasmonProblem,'spectrum',track):run(cfg,resume=root)
            result=json.loads((folder/'trial/results.json').read_text())
            self.assertEqual(result['restored_evaluations'],4)
            self.assertEqual(len(calls),2) # target generation and independent verification
            self.assertEqual(len(list((root/'attempts').iterdir())),1)
    def test_sweep_confirmation_uses_held_out_seeds(self):
        cfg=self.config();cfg['run']['evaluation_budget']=2
        with tempfile.TemporaryDirectory() as temp:
            source=Path(temp)/'sweep.json';write_json(source,dict(base=cfg,variants=[dict(name='baseline',overrides={})],screening=dict(seeds=[1],evaluation_budget=2),confirmation=dict(seeds=[2],evaluation_budget=2,challengers=0)))
            root=sweep(source,Path(temp)/'output')
            selection=json.loads((root/'selection.json').read_text());self.assertEqual(selection['selected'],['baseline'])
            self.assertTrue((root/'confirmation_baseline_000/seed_2/trial/best.npz').exists())
    def test_all_optimization_configs_normalize(self):
        for file in (ROOT/'configs').glob('*.json'):
            cfg=json.loads(file.read_text())
            if 'problem' in cfg and 'solver' in cfg:normalize(cfg)
            if 'base' in cfg and isinstance(cfg['base'],dict):
                for variant in cfg.get('variants',[{'overrides':{}}]):
                    from artifacts import merged
                    normalize(merged(cfg['base'],variant['overrides']))
    def test_forward_logs_time_and_source(self):
        with tempfile.TemporaryDirectory() as temp:
            root=forward_run(ROOT/'configs/forward_triangle.json',Path(temp)/'forward')
            state=json.loads((root/'run.json').read_text())
            self.assertEqual(state['status'],'complete');self.assertGreater(state['wall_seconds'],0)
            self.assertTrue((root/'source/forward.py').exists());self.assertTrue((root/'spectrum.npz').exists())

if __name__=='__main__':unittest.main()

class SharedSafetyTests(unittest.TestCase):
    def test_coordinator_lock_rejects_duplicate(self):
        from artifacts import run_lock
        with tempfile.TemporaryDirectory() as temp:
            with run_lock(Path(temp)/'run'):
                with self.assertRaisesRegex(RuntimeError,'already holds'):
                    with run_lock(Path(temp)/'run'):pass
    def test_peak_confirmation_selection_ignores_analysis_mse(self):
        cfg=json.loads((ROOT/'configs/smoke_fastmap.json').read_text())
        def fake_run(case,output):
            output=Path(output);output.mkdir()
            name=output.name
            loss=.1 if 'good' in name else .8
            write_json(output/'run.json',dict(status='complete',runs=[dict(status='complete',best_objective=loss,objective_metrics={'spectrum_mse':99 if loss==.1 else 0})]))
            return output
        with tempfile.TemporaryDirectory() as temp:
            source=Path(temp)/'sweep.json'
            write_json(source,dict(base=cfg,variants=[dict(name='baseline',overrides={}),dict(name='good',overrides={}),dict(name='bad',overrides={})],screening=dict(seeds=[1],evaluation_budget=2),confirmation=dict(seeds=[2],evaluation_budget=2,challengers=1)))
            with patch('execution.run',side_effect=fake_run):root=sweep(source,Path(temp)/'result')
            selected=json.loads((root/'selection.json').read_text())['selected']
            self.assertEqual(selected,['baseline','good'])
