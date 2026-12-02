"""Result contract for problem-independent optimization experiments."""

from dataclasses import dataclass, field

import numpy as np


@dataclass
class SolverResult:
    best_candidate: np.ndarray
    best_objective: float
    evaluations: int
    best_objective_history: list[float] = field(default_factory=list)
    diagnostics: dict = field(default_factory=dict)


def get_solver(name):
    """Select a numerical solver for direct Python use; CLI runs use execution.py."""
    if name == 'random_search':
        from random_search import solve
    elif name == 'staged_reconstruction':
        from staged_reconstruction import solve
    elif name == 'fastmap':
        from optimizer import solve
    else:
        raise ValueError(f'Unknown solver {name!r}')
    return solve
