"""Temporary migration alias; implementation lives in mutations.py."""
import sys
import mutations as _implementation
sys.modules[__name__] = _implementation
