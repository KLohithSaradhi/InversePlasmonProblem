"""Temporary migration alias; implementation lives in random_search.py."""
import sys
import random_search as _implementation
sys.modules[__name__] = _implementation
