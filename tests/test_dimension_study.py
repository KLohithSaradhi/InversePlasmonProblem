"""Metrics must measure actual unscaled distance reconstruction."""
import unittest
import numpy as np
from scipy.spatial.distance import cdist
from study.dimension_study import pair_metrics,neighbor_recall,features,project,ordering_diagnostics
from optimizer import _load_fastmap

class DimensionStudyTests(unittest.TestCase):
    def test_exact_collapsed_and_contracting_distances(self):
        d=np.array([3.,4.]);exact=pair_metrics(d,d)
        self.assertEqual(exact['energy_retained'],1);self.assertEqual(exact['normalized_stress'],0)
        collapsed=pair_metrics(d,np.zeros_like(d))
        self.assertEqual(collapsed['energy_retained'],0);self.assertEqual(collapsed['normalized_stress'],1)
        half=pair_metrics(d,d/2)
        self.assertEqual(half['energy_retained'],.25);self.assertEqual(half['normalized_stress'],.5)
        expanded=pair_metrics(d,d*2)
        self.assertEqual(expanded['energy_retained'],4);self.assertEqual(expanded['distance_expansion_fraction'],1)

    def test_complex_features_preserve_frobenius_distance(self):
        rng=np.random.default_rng(3);s=rng.normal(size=(5,3,3))+1j*rng.normal(size=(5,3,3));x=features(s)
        for i in range(5):
            for j in range(5):self.assertAlmostEqual(np.linalg.norm(s[i]-s[j]),np.linalg.norm(x[i]-x[j]),places=12)

    def test_neighbor_recall_excludes_self(self):
        d=np.array([[0,1,4],[1,0,2],[4,2,0]],dtype=float)
        self.assertEqual(neighbor_recall(d,d,1,diagonal=True),1)
        p=np.array([[0,4,1],[4,0,2],[1,2,0]],dtype=float)
        self.assertAlmostEqual(neighbor_recall(d,p,1,diagonal=True),0)

    def test_single_move_alignment_undoes_sorted_row_permutation(self):
        record={"parents":[[0,2]],"parent_indices":[0],"operators":["local"],"n_points":2,"repeat":0}
        signatures=np.array([np.diag([1.,2.]),np.diag([2.,1.])])
        row=ordering_diagnostics([(0,2),(2,3)],signatures,record)[0]
        self.assertEqual(row["reordered_particle_rows"],2)
        self.assertEqual(row["particle_aligned_distance"],0)
        self.assertAlmostEqual(row["canonical_distance"],np.sqrt(2))

    def test_external_fastmap_prefix_and_heldout_projection(self):
        _load_fastmap();from fastmap import FastMap
        x=np.random.default_rng(6).normal(size=(15,5));d=cdist(x,x);plan={'pivot_iterations':10,'threshold':0}
        p,_,_,_=project(FastMap,d,10,3,42,plan);short,_,_,_=project(FastMap,d,10,1,42,plan)
        np.testing.assert_allclose(p[:,:1],short,rtol=1e-12,atol=1e-12)
        self.assertTrue(np.all(cdist(p,p)<=d+1e-10))

if __name__=='__main__':unittest.main()
