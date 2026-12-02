"""Temporary import alias during script consolidation."""
import sys
import study.correlation as _implementation
sys.modules[__name__] = _implementation
