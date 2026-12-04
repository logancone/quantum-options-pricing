"""Method A: Crank-Nicolson, (I - dt/2 A) u^{n+1} = (I + dt/2 A) u^n with A = -iH.

Norm-preserving; the time error shrinks like dt^2.
"""

import numpy as np
from scipy.linalg import lu_factor, lu_solve


def solve(problem, times, dt):
    """states[k] is u at times[k]. Each time should be a multiple of dt."""
    A = -1j * problem.H
    I = np.eye(len(problem.x))
    L_lu = lu_factor(I - (dt / 2) * A)  # L never changes: factor once, reuse every step
    R = I + (dt / 2) * A

    u = problem.u0.copy()
    states = np.zeros((len(times), len(u)), dtype=complex)
    step = 0
    for k, t in enumerate(times):
        while step < round(t / dt):
            u = lu_solve(L_lu, R @ u)
            step += 1
        states[k] = u
    return states
