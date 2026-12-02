"""Temporary import alias during script consolidation."""
import sys
import study.dimension_study as _implementation
sys.modules[__name__] = _implementation
