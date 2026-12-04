"""Method B: the exact propagator u(t) = e^{-iHt} u0 (no time error; the reference)."""

import numpy as np
from scipy.linalg import expm


def solve(problem, times):
    """states[k] is u at times[k]."""
    return np.array([expm(-1j * problem.H * t) @ problem.u0 for t in times])
