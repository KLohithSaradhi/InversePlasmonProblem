"""Temporary import alias during script consolidation."""
import sys
import study.descriptor_study as _implementation
sys.modules[__name__] = _implementation
