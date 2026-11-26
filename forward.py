#!/usr/bin/env python3
"""Compatibility entry point for problems.plasmon.forward."""

import sys

from problems.plasmon import forward as _implementation

if __name__ == "__main__":
    raise SystemExit(_implementation.main())
else:
    sys.modules[__name__] = _implementation
