"""Temporary migration alias; implementation lives in distances.py."""
import sys
import distances as _implementation
sys.modules[__name__] = _implementation
