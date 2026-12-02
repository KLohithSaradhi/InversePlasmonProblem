"""Temporary migration alias; implementation lives in plotting.py."""
import sys
import plotting as _implementation
sys.modules[__name__] = _implementation
