"""Temporary migration alias; implementation lives in problem.py."""
import sys
import problem as _implementation
sys.modules[__name__] = _implementation
