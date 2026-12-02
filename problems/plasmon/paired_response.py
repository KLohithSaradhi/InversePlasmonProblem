"""Temporary migration alias; implementation lives in paired_response.py."""
import sys
import paired_response as _implementation
sys.modules[__name__] = _implementation
