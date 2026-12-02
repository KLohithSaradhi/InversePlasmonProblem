"""Temporary migration alias; implementation lives in checkpoint.py."""
import sys
import checkpoint as _implementation
sys.modules[__name__] = _implementation
