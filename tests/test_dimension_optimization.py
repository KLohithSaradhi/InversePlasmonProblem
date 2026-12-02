"""Controlled dimension changes must not alter physics or mutation settings."""
import json
from pathlib import Path
import unittest
import numpy as np
from experiment import dimension_base
from optimizer import create_optimizer
from problem import PlasmonProblem
import torch

ROOT=Path(__file__).resolve().parents[1]
class DimensionOptimizationTests(unittest.TestCase):
    def test_only_embedding_dimension_changes(self):
        base=json.loads((ROOT/'tests/fixtures/algorithm_sweep_base.json').read_text());original=json.loads(json.dumps(base))
        for dimensions in [3,8,12,16]:
            result=dimension_base(base,dimensions);self.assertEqual(result['solver']['embedding']['dimensions'],dimensions)
            result['solver']['embedding']['dimensions']=base['solver']['embedding']['dimensions'];self.assertEqual(result,base)
        self.assertEqual(base,original)
        for bad in [0,-1,True,1.5]:
            with self.assertRaises(ValueError):dimension_base(base,bad)

    def test_initial_pool_and_embedding_prefixes_are_paired(self):
        previous=torch.get_num_threads();torch.set_num_threads(1)
        try:
            base=json.loads((ROOT/'tests/fixtures/algorithm_sweep_base.json').read_text());p=PlasmonProblem.from_config(base['problem'])
            pools=[];points=[]
            for dimensions in [3,8,12,16]:
                b=dimension_base(base,dimensions);optimizer=create_optimizer(p,**b['solver']);optimizer.ask()
                pools.append(np.asarray(optimizer.candidates));points.append(optimizer._points.copy())
            for pool,point in zip(pools[1:],points[1:]):
                np.testing.assert_array_equal(pool,pools[0]);np.testing.assert_allclose(point[:,:3],points[0],rtol=1e-12,atol=1e-12)
        finally:torch.set_num_threads(previous)

if __name__=='__main__':unittest.main()
