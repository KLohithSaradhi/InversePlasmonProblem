"""Finite differences, coupled physics and feasible finite-hop predictions."""
import json,math
from pathlib import Path
import unittest
import numpy as np
import torch
from distances import GridConfigurationCodec
from mutations import MixedGridSampler
from problem import PlasmonProblem
from forward import forward_pass
from gradient_moves import hamiltonian,spectrum_from_h,proxy_loss,ranked_hops,GradientOracle

ROOT=Path(__file__).resolve().parents[1]

class GradientMoveTests(unittest.TestCase):
    def setUp(self):
        self.previous=torch.get_num_threads();torch.set_num_threads(1)
        base=json.loads((ROOT/'tests/fixtures/algorithm_sweep_base.json').read_text())
        config=base['problem'];config.update(n_points=5,frequency_resolution=31,spectrum_backend='paired')
        self.p=PlasmonProblem.from_config(config);self.r=self.p.sample(42).reshape(2,5);self.target=self.p.sample(123).reshape(2,5)
    def tearDown(self):torch.set_num_threads(self.previous)

    def test_autograd_spectrum_matches_reference_at_same_broadening(self):
        frequencies=[.1,2.7,5.3,10.1]
        physical={**self.p.physical,'gamma':.1}
        with torch.no_grad():
            expected=forward_pass(self.r,frequencies,**physical)
            actual=spectrum_from_h(hamiltonian(self.r,physical),frequencies,physical,gamma=.1,mode_temperature=0)
        np.testing.assert_allclose(actual.numpy(),[v.first_eels for v in expected.frequency_results],rtol=2e-9,atol=2e-11)

    def test_proxy_gradient_matches_central_finite_difference(self):
        frequencies=np.linspace(.1,30,61);physical=self.p.physical
        h=hamiltonian(self.r,physical).detach().requires_grad_(True)
        with torch.no_grad():target=spectrum_from_h(hamiltonian(self.target,physical),frequencies,physical,gamma=.1)
        loss=proxy_loss(spectrum_from_h(h,frequencies,physical,gamma=.1),target)
        gradient=torch.autograd.grad(loss,h)[0]
        rng=np.random.default_rng(7);d=torch.tensor(rng.normal(size=(5,5)),dtype=torch.float64);d=(d+d.T)/2;d=d-torch.diag(torch.diag(d));d=d/torch.linalg.vector_norm(d)
        eps=1e-5
        with torch.no_grad():
            plus=proxy_loss(spectrum_from_h(h+eps*d,frequencies,physical,gamma=.1),target)
            minus=proxy_loss(spectrum_from_h(h-eps*d,frequencies,physical,gamma=.1),target)
        finite=float((plus-minus)/(2*eps));analytic=float((gradient*d).sum())
        self.assertTrue(np.isfinite(gradient.numpy()).all())
        self.assertAlmostEqual(analytic,finite,delta=max(2e-7,abs(finite)*2e-4))

    def test_legal_hop_prediction_matches_exact_rank_two_matrix_change(self):
        codec=GridConfigurationCodec(self.p);sampler=MixedGridSampler(self.p,seed=42);sites=codec.encode(self.r)
        positions=codec.decode(sites).reshape(2,5);h=hamiltonian(positions,self.p.physical).numpy()
        g=np.random.default_rng(10).normal(size=(5,5));g=(g+g.T)/2
        rows=ranked_hops(codec,sampler,sites,g)
        self.assertTrue(rows);self.assertEqual([r['predicted_change'] for r in rows],sorted(r['predicted_change'] for r in rows))
        for row in rows:
            self.assertEqual(codec.validate_sites(row['sites']),row['sites'])
            moved=positions.copy();i=sites.index(row['source'])
            moved[:,i]=np.array(np.unravel_index(row['destination'],self.p.grid_shape))*.05
            change=hamiltonian(moved,self.p.physical).numpy()-h
            self.assertLessEqual(np.linalg.matrix_rank(change,tol=1e-10),2)
            self.assertAlmostEqual(float((g*change).sum()),row['predicted_change'],places=10)

    def test_gradient_oracle_records_finite_forward_and_backward_costs(self):
        oracle=GradientOracle(self.target,self.p.physical,[{'fraction':0,'gamma':.1,'frequency_count':31}])
        gradient,record=oracle.gradient(self.r,0)
        self.assertEqual(gradient.shape,(5,5));self.assertTrue(np.isfinite(gradient).all())
        self.assertGreater(record['proxy_forward_seconds'],0);self.assertGreater(record['proxy_backward_seconds'],0)
        self.assertEqual(oracle.stage(.9),0)

if __name__=='__main__':unittest.main()
