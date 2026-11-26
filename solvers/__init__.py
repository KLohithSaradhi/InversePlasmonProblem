"""Optimization algorithms operating on problem definitions.

The existing reconstruction solver is in staged_reconstruction. New black-box
solvers can use the Problem protocol without depending on plasmon internals.
"""


def get_solver(name):
    if name == "random_search":
        from .random_search import solve
    elif name == "staged_reconstruction":
        from .staged_reconstruction import solve
    elif name == "fastmap":
        from FastMapSolver import solve
    else:
        raise ValueError(f"unknown solver {name!r}; choose random_search, staged_reconstruction, or fastmap")
    return solve
