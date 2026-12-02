"""Temporary migration alias; implementation lives in descriptors.py."""
import sys
import descriptors as _implementation
sys.modules[__name__] = _implementation
