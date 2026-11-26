#!/usr/bin/env python3
"""Compatibility entry point for solvers.staged_reconstruction."""

import sys

from solvers import staged_reconstruction as _implementation

if __name__ == "__main__":
    raise SystemExit(_implementation.main())
else:
    sys.modules[__name__] = _implementation
