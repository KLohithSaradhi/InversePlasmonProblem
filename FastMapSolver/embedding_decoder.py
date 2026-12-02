"""Temporary migration alias; implementation lives in decoder.py."""
import sys
import decoder as _implementation
sys.modules[__name__] = _implementation
