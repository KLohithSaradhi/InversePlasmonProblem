"""Temporary migration alias; implementation lives in forward.py."""
import sys
import forward as _implementation
sys.modules[__name__] = _implementation
