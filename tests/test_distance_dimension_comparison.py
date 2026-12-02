"""A distance comparison may change only the distance and dimension settings."""
import json
from pathlib import Path
import unittest
import numpy as np
import torch
from optimizer import create_optimizer
from experiment import dimension_base
from problem import PlasmonProblem
ROOT=Path(__file__).resolve().parents[1]
class DistanceDimensionComparisonTests(unittest.TestCase):
    def test_only_distance_and_dimension_change(self):
        base=json.loads((ROOT/'tests/fixtures/algorithm_sweep_base.json').read_text());snapshot=json.loads(json.dumps(base))
        for kind in ['susceptibility','bare_transitions']:
            for dimensions in [3,8,12,16]:
                changed=dimension_base(base,dimensions,kind)
                self.assertEqual(changed['solver']['distance'],{'type':kind});self.assertEqual(changed['solver']['embedding']['dimensions'],dimensions)
                changed['solver']['distance']=base['solver']['distance'];changed['solver']['embedding']['dimensions']=3
                self.assertEqual(changed,base)
        self.assertEqual(base,snapshot)
        with self.assertRaises(ValueError):dimension_base(base,3,'invalid')

    def test_pools_match_across_distances_and_prefixes_match_within_distance(self):
        previous=torch.get_num_threads();torch.set_num_threads(1)
        try:
            base=json.loads((ROOT/'tests/fixtures/algorithm_sweep_base.json').read_text())
            for n in [10,20]:
                problem=PlasmonProblem.from_config({**base['problem'],'n_points':n});reference=None
                for kind in ['susceptibility','bare_transitions']:
                    prefix=None
                    for dimensions in [3,8,12,16]:
                        optimizer=create_optimizer(problem,**dimension_base(base,dimensions,kind)['solver']);pool=np.asarray(optimizer.candidates)
                        if reference is None:reference=pool.copy()
                        np.testing.assert_array_equal(pool,reference);optimizer.ask();points=optimizer._points
                        self.assertEqual(points.shape,(32,dimensions));self.assertTrue(np.isfinite(points).all())
                        if prefix is None:prefix=points[:,:3].copy()
                        np.testing.assert_allclose(points[:,:3],prefix,rtol=1e-12,atol=1e-12)
                        self.assertEqual(optimizer.metric.settings()['type'],kind)
        finally:torch.set_num_threads(previous)

if __name__=='__main__':unittest.main()
