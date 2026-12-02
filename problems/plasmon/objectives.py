"""Temporary migration alias; implementation lives in objectives.py."""
import sys
import objectives as _implementation
sys.modules[__name__] = _implementation
