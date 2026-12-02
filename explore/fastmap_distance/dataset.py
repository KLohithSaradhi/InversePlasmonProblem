"""Temporary import alias during script consolidation."""
import sys
import study.dataset as _implementation
sys.modules[__name__] = _implementation
