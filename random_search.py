"""Independent feasible sampling baseline using the Problem contract."""

import math

import numpy as np

from problem_protocol import Problem
from solver_types import SolverResult


def solve(problem: Problem, *, evaluation_budget: int = 100, seed: int = 42):
    if isinstance(evaluation_budget, bool) or not isinstance(evaluation_budget, int) or evaluation_budget < 1:
        raise ValueError("evaluation_budget must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    rng = np.random.default_rng(seed)
    best, best_loss, history = None, math.inf, []
    controller=RandomController(problem)
    seen=set()
    while len(history)<evaluation_budget and len(seen)<controller.sampler.capacity:
        candidate=problem.sample(int(rng.integers(2**63)))
        key=controller.metric.codec.encode(candidate)
        if key in seen:continue
        seen.add(key)
        loss=float(problem.evaluate(candidate))
        if not math.isfinite(loss):raise ValueError('Objective must be finite')
        if best is None or loss<best_loss:best,best_loss=candidate.copy(),loss
        history.append(best_loss)
    return SolverResult(best,best_loss,len(history),history,{'stop_reason':'evaluation_budget' if len(history)==evaluation_budget else 'grid_space_exhausted'})


class ContinuousCodec:
    def __init__(self, problem): self.problem = problem
    def encode(self, candidate):
        positions = self.problem.coordinates(candidate).numpy()
        order = np.lexsort(tuple(positions[axis] for axis in reversed(range(positions.shape[0]))))
        return tuple(positions[:, order].reshape(-1).tolist())
    def decode(self, key): return np.asarray(key, dtype=float)

class RandomController:
    def __init__(self, problem):
        from types import SimpleNamespace
        from mutations import MixedGridSampler
        self.candidates = []
        self.sampler = MixedGridSampler(problem) if problem.grid_spacing is not None else SimpleNamespace(codec=ContinuousCodec(problem), capacity=1 if not any(problem.bounds) else float('inf'))
        self.metric = SimpleNamespace(codec=self.sampler.codec, diagnostics=lambda: {'type': 'none', 'signature_evaluations': 0})
    def _result_details(self):
        return {'diagnostics': {'round_history': [], 'rounds_started': 0, 'effective_settings': {'method': 'random_search'}}}
