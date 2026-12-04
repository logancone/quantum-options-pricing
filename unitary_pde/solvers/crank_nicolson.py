"""Method A: Crank-Nicolson time stepping.

We have du/dt = A u with A = -iH (because i du/dt = H u). Crank-Nicolson
averages the right-hand side over the old and new time levels:

    (u^{n+1} - u^n) / dt = A (u^n + u^{n+1}) / 2

Moving the u^{n+1} terms to the left gives one linear solve per step:

    (I - dt/2 A) u^{n+1} = (I + dt/2 A) u^n

Ported from crank_nicolson.py. When H is Hermitian this step is exactly
norm-preserving (up to rounding), but its phases are only approximate: the
time error shrinks like dt^2.
"""

import time

import numpy as np
from scipy.linalg import lu_factor, lu_solve

from unitary_pde.core import DiscreteProblem, SolverResult, check_times


def steps_for_times(times: np.ndarray, dt: float) -> list[int]:
    """Number of dt-steps needed to reach each output time.

    Raises ValueError if some time is not an integer multiple of dt (within
    1e-9 * dt). The old code used round(T / dt), which silently stops at the
    wrong time when T / dt is not a whole number.
    """
    steps = []
    for t in times:
        n = round(t / dt)
        if abs(n * dt - t) > 1e-9 * dt:
            raise ValueError(
                f"output time t = {t} is not an integer multiple of dt = {dt} "
                f"(t / dt = {t / dt:.6f})"
            )
        steps.append(n)
    return steps


def solve(problem: DiscreteProblem, times: np.ndarray, dt: float) -> SolverResult:
    """Run Crank-Nicolson from t = 0 to times[-1], saving u at each requested time.

    Args:
        problem (DiscreteProblem): The grid, H and u0 (see core.py).
        times (np.ndarray): Output times. Must start at 0, and each must be a multiple of dt.
        dt (float): The time step.

    Returns:
        SolverResult: states[k] is u at times[k].
    """
    times = np.asarray(times, dtype=float)
    check_times(times)
    steps = steps_for_times(times, dt)

    start = time.perf_counter()

    N = len(problem.x)
    A = -1j * problem.H  # du/dt = A u, since i du/dt = H u

    # Note: L here is the left-hand matrix (as in the original code), not the domain length
    I = np.eye(N)
    L = I - (dt / 2) * A
    R = I + (dt / 2) * A

    # L never changes, so factor it ONCE as L = P * (lower triangle) * (upper triangle).
    # Each step then only needs two quick triangular solves (lu_solve) instead of
    # redoing the whole elimination. np.linalg.solve(L, rhs) gives the same answer,
    # but refactors L on every step: ~N^3 work per step instead of ~N^2.
    # (L is NOT tridiagonal: the periodic wrap puts entries in the corners
    # L[0, N-1] and L[N-1, 0], so the Thomas algorithm doesn't apply directly.)
    L_lu = lu_factor(L)

    # Complex copy of u0, so the loop never changes problem.u0
    u = np.array(problem.u0, dtype=complex)

    states = np.zeros((len(times), N), dtype=complex)
    states[0] = u.copy()  # times[0] = 0, i.e. 0 steps
    k = 1  # index of the next output time to save

    for step in range(1, steps[-1] + 1):
        rhs = R @ u
        u = lu_solve(L_lu, rhs)  # solves L u = rhs, same as np.linalg.solve(L, rhs)

        if k < len(times) and step == steps[k]:
            states[k] = u.copy()
            k += 1

    runtime_s = time.perf_counter() - start

    return SolverResult(
        method="A: Crank-Nicolson",
        times=times,
        states=states,
        runtime_s=runtime_s,
        info={"dt": dt, "steps": steps[-1]},
    )
