"""Temporary migration alias; implementation lives in instrumentation.py."""
import sys
import instrumentation as _implementation
sys.modules[__name__] = _implementation
