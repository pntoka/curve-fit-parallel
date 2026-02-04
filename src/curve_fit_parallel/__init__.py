"""Parallel curve fitting for slow-to-evaluate functions."""

from .curve_fit import curve_fit_parallel
from .lsq_parallel import least_squares_parallel

__version__ = "0.1.0"
__all__ = ["curve_fit_parallel", "least_squares_parallel"]