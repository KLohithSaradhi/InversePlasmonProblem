"""Temporary migration alias; implementation lives in optimizer.py."""
import sys
import optimizer as _implementation
sys.modules[__name__] = _implementation
