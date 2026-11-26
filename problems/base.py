"""Small contract for scalar black-box minimization over real candidate vectors."""

from typing import Protocol

import numpy as np


class Problem(Protocol):
    @property
    def dimension(self) -> int: ...

    def sample(self, seed: int, max_attempts: int = 10000) -> np.ndarray: ...

    def evaluate(self, candidate: np.ndarray) -> float: ...
