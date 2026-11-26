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
