"""Independent feasible sampling baseline using the Problem contract."""

import math

import numpy as np

from problems.base import Problem
from .base import SolverResult


def solve(problem: Problem, *, evaluation_budget: int = 100, seed: int = 42):
    if isinstance(evaluation_budget, bool) or not isinstance(evaluation_budget, int) or evaluation_budget < 1:
        raise ValueError("evaluation_budget must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    rng = np.random.default_rng(seed)
    best, best_loss, history = None, math.inf, []
    for _ in range(evaluation_budget):
        candidate = problem.sample(int(rng.integers(2**63)))
        loss = float(problem.evaluate(candidate))
        if not math.isfinite(loss):
            raise ValueError("objective must be finite for feasible random candidates")
        if best is None or loss < best_loss:
            best, best_loss = candidate.copy(), loss
        history.append(best_loss)
    return SolverResult(best, best_loss, evaluation_budget, history)
