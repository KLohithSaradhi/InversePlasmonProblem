"""Temporary migration alias; implementation lives in gradient_moves.py."""
import sys
import gradient_moves as _implementation
sys.modules[__name__] = _implementation
