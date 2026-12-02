"""Migration alias for the canonical plot functions."""
import sys
import study.plotting as _implementation
sys.modules[__name__]=_implementation
