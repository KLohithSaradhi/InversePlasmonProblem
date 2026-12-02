"""Temporary migration alias; implementation lives in staged_reconstruction.py."""
import sys
import staged_reconstruction as _implementation
sys.modules[__name__] = _implementation
