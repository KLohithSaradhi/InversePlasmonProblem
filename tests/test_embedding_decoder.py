"""Exact descriptor/gradient checks and legal, reproducible decoder proposals."""
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import torch

from optimizer import create_optimizer
from descriptor_distances import wasserstein_1d
from distances import GridConfigurationCodec
from decoder import (DecoderConfig, DecoderObjective,
    FrozenProjection, bare_transitions, continuous_decode, snap_unique, uniform_w1)
from descriptors import descriptor, transition_system
from problem import PlasmonProblem

ROOT = Path(__file__).resolve().parents[1]


class EmbeddingDecoderTests(unittest.TestCase):
    def setUp(self):
        self.previous = torch.get_num_threads()
        torch.set_num_threads(1)
        self.base = json.loads((ROOT / 'tests/fixtures/algorithm_sweep_base.json').read_text())

    def tearDown(self):
        torch.set_num_threads(self.previous)

    def problem(self, n=10):
        return PlasmonProblem.from_config({**self.base['problem'], 'n_points': n})

    def test_transitions_match_production_at_both_sizes(self):
        for n in [10, 20]:
            p = self.problem(n)
            for seed in [42, 123]:
                r = p.sample(seed).reshape(2, n)
                expected, _ = descriptor(transition_system(r, p.physical), 'bare_transitions')
                actual = bare_transitions(r, p.physical).detach().numpy()
                np.testing.assert_allclose(actual, expected[:, 0], rtol=1e-12, atol=1e-12)

    def test_uniform_w1_matches_unequal_count_production_and_gradient(self):
        for n, m in [(3, 3), (3, 5), (8, 11)]:
            rng = np.random.default_rng(n * 100 + m)
            a, b = rng.normal(size=n), rng.normal(size=m)
            x = torch.tensor(a, dtype=torch.float64, requires_grad=True)
            y = torch.tensor(b, dtype=torch.float64)
            value = uniform_w1(x, y)
            expected = wasserstein_1d(np.c_[a, np.ones(n)], np.c_[b, np.ones(m)])
            self.assertAlmostEqual(float(value.detach()), expected, places=12)
            gradient = torch.autograd.grad(value, x)[0].numpy()
            for i in range(n):
                plus, minus = a.copy(), a.copy()
                plus[i] += 1e-6
                minus[i] -= 1e-6
                finite = (float(uniform_w1(torch.tensor(plus), y)) -
                    float(uniform_w1(torch.tensor(minus), y))) / 2e-6
                self.assertAlmostEqual(gradient[i], finite, places=7)

    def test_decoder_objective_gradient_matches_positions_finite_difference(self):
        p = self.problem()
        refs = [descriptor(transition_system(p.sample(seed).reshape(2, 10), p.physical),
            'bare_transitions')[0] for seed in [1, 2, 3]]
        objective = DecoderObjective(p.physical, refs, [.3, .5, .7])
        r = torch.tensor(p.sample(42).reshape(2, 10), dtype=torch.float64, requires_grad=True)
        value = objective(r)
        gradient = torch.autograd.grad(value, r)[0].numpy()
        direction = np.random.default_rng(7).normal(size=(2, 10))
        direction /= np.linalg.norm(direction)
        eps = 1e-7
        with torch.no_grad():
            finite = (float(objective(r + eps * torch.tensor(direction))) -
                      float(objective(r - eps * torch.tensor(direction)))) / (2 * eps)
        predicted = float((gradient * direction).sum())
        self.assertAlmostEqual(predicted, finite, delta=max(1e-5, abs(finite) * 3e-4))

    def test_continuous_decode_reduces_loss_and_obeys_bounds(self):
        p = self.problem()
        initial = p.sample(42).reshape(2, 10)
        refs = [descriptor(transition_system(p.sample(seed).reshape(2, 10), p.physical),
            'bare_transitions')[0] for seed in [1, 2, 3]]
        objective = DecoderObjective(p.physical, refs, [.3, .5, .7])
        result, record = continuous_decode(initial, objective, p.bounds, p.grid_spacing,
            DecoderConfig(gradient_steps=8))
        self.assertLess(record['continuous_loss'], record['initial_loss'])
        self.assertTrue(np.all(result >= 0) and np.all(result <= 1))
        self.assertLessEqual(float(np.abs(result - initial).max()), 4 * p.grid_spacing + 1e-12)
        losses = [record['initial_loss']] + [r['loss'] for r in record['trace']]
        self.assertTrue(all(a >= b for a, b in zip(losses, losses[1:])))

    def test_grid_assignment_preserves_count_despite_rounding_collisions(self):
        codec = GridConfigurationCodec(self.problem())
        key = snap_unique(np.full((2, 10), .501), codec)
        self.assertEqual(len(set(key)), 10)
        self.assertEqual(codec.encode(codec.decode(key)), key)

    def test_frozen_projection_matches_actual_map_and_position_gradient(self):
        p = self.problem()
        optimizer = create_optimizer(p, pool_size=16, distance={'type': 'bare_transitions'},
            embedding={'dimensions': 16})
        optimizer.ask()
        projector = FrozenProjection(optimizer._model)
        positions = p.sample(123).reshape(2, 10)
        r = torch.tensor(positions, dtype=torch.float64, requires_grad=True)
        coordinates = projector(bare_transitions(r, p.physical))
        signature = optimizer.metric.signature(positions)
        np.testing.assert_allclose(coordinates.detach().numpy()[projector.active],
            optimizer._model.get_coord(signature)[projector.active], rtol=1e-8, atol=1e-9)
        direction = np.random.default_rng(12).normal(size=(2, 10))
        direction /= np.linalg.norm(direction)
        weights = torch.arange(1, 17, dtype=torch.float64) / 16
        gradient = torch.autograd.grad((coordinates * weights).sum(), r)[0]
        eps = 1e-7
        with torch.no_grad():
            plus = projector(bare_transitions(r + eps * torch.tensor(direction), p.physical))
            minus = projector(bare_transitions(r - eps * torch.tensor(direction), p.physical))
            finite = float(((plus - minus) * weights).sum() / (2 * eps))
        analytic = float((gradient * torch.tensor(direction)).sum())
        self.assertAlmostEqual(analytic, finite, delta=max(1e-5, abs(finite)*5e-4))

    def test_optimizer_uses_only_descriptors_and_returns_legal_unique_children(self):
        settings = dict(pool_size=12, run={'seed': 42, 'evaluation_budget': 30},
            search={'num_starts': 3, 'round_evaluation_budget': 6, 'retain_global_best': True},
            embedding={'dimensions': 8}, distance={'type': 'bare_transitions'},
            mutation={'gradient_steps': 3, 'backtracking_steps': 3, 'repair_steps': 1, 'repair_trials': 3})
        p = self.problem(5)
        p.objective = {'type': 'mse'}
        reference_pool = create_optimizer(p, **{k: v for k, v in settings.items() if k != 'mutation'}).candidates
        optimizer = create_optimizer(p, **settings)
        np.testing.assert_array_equal(optimizer.candidates, reference_pool)
        observed = []
        def cheap(candidate):
            observed.append(optimizer.sampler.codec.encode(candidate))
            return float(np.sum(candidate ** 2))
        with patch.object(PlasmonProblem, 'spectrum', side_effect=AssertionError('Decoder called spectrum')):
            result = optimizer.minimize(cheap)
        self.assertEqual(result.evaluations, 30)
        self.assertEqual(len(observed), len(set(observed)))
        records = result.diagnostics['embedding_decoder']['records']
        self.assertTrue(records)
        accepted = [r for r in records if r['status'] == 'accepted']
        self.assertTrue(accepted)
        for record in accepted:
            self.assertEqual(optimizer.sampler.codec.validate_sites(record['sites']), tuple(record['sites']))
            self.assertAlmostEqual(record['exact_loss'], record['repaired_loss'], places=8)

    def test_invalid_or_incompatible_mutation_rejected(self):
        for config in [{'gradient_steps': 0}, {'fraction': 1.1}, {'noise_fraction': float('nan')}]:
            with self.assertRaises(ValueError):
                DecoderConfig(**config)
        with self.assertRaises(ValueError):
            create_optimizer(self.problem(), mutation={})
        with self.assertRaises(ValueError):
            create_optimizer(self.problem(100), distance={'type': 'bare_transitions'}, mutation={})

    def test_direct_projection_mutation_has_exact_legal_endpoints(self):
        p = self.problem(5)
        p.objective = {'type': 'mse'}
        optimizer = create_optimizer(p, pool_size=12,
            run={'seed': 43, 'evaluation_budget': 24},
            search={'num_starts': 3, 'round_evaluation_budget': 6, 'retain_global_best': True},
            embedding={'dimensions': 16}, distance={'type': 'bare_transitions'},
            mutation={'objective': 'projection', 'gradient_steps': 3, 'repair_steps': 1, 'repair_trials': 3})
        with patch.object(PlasmonProblem, 'spectrum', side_effect=AssertionError('Spectrum used by decoder')):
            result = optimizer.minimize(lambda x: float(np.sum(x ** 2)))
        records = result.diagnostics['embedding_decoder']['records']
        self.assertTrue(records)
        accepted = [r for r in records if r['status'] == 'accepted']
        self.assertTrue(accepted)
        for r in accepted:
            self.assertEqual(r['objective_mode'], 'projection')
            self.assertAlmostEqual(r['exact_projection_loss'], r['repaired_loss'], places=8)
            self.assertEqual(len(set(r['sites'])), 5)

    def test_twenty_electron_position_gradient(self):
        p = self.problem(20)
        refs = [descriptor(transition_system(p.sample(seed).reshape(2, 20), p.physical),
            'bare_transitions')[0] for seed in [1, 2, 3]]
        objective = DecoderObjective(p.physical, refs, [.3, .5, .7])
        r = torch.tensor(p.sample(42).reshape(2, 20), dtype=torch.float64, requires_grad=True)
        gradient = torch.autograd.grad(objective(r), r)[0]
        direction = torch.tensor(np.random.default_rng(7).normal(size=(2, 20)), dtype=torch.float64)
        direction /= torch.linalg.vector_norm(direction)
        eps = 1e-7
        with torch.no_grad():
            finite = float((objective(r + eps * direction) - objective(r - eps * direction)) / (2 * eps))
        analytic = float((gradient * direction).sum())
        self.assertAlmostEqual(analytic, finite, delta=max(1e-5, abs(finite) * 5e-4))


if __name__ == '__main__':
    unittest.main()
