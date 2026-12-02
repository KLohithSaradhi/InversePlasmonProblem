"""Temporary migration alias; implementation lives in descriptor_distances.py."""
import sys
import descriptor_distances as _implementation
sys.modules[__name__] = _implementation
