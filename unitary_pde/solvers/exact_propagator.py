"""Method B: the exact propagator u(t) = e^{-iHt} u0.

Since i du/dt = H u with a time-independent H, the solution is exactly

    u(t) = e^{-iHt} u0

so there is no time-stepping error: the only error left is from the spatial
discretization (the finite-difference H). That makes this the reference the
other two methods are compared against.

Two ways to compute it:
  "expm": scipy.linalg.expm builds the matrix e^{-iHt} directly (default).
  "eigh": ported from free_particle_periodic_ring.py. Diagonalize H = V diag(E) V^dagger
          (V's columns are the eigenvectors), then e^{-iHt} = V diag(e^{-iEt}) V^dagger.
"""

import time

import numpy as np
from scipy.linalg import eigh, expm

from unitary_pde.core import DiscreteProblem, SolverResult, check_hermitian, check_times


def solve(problem: DiscreteProblem, times: np.ndarray, method: str = "expm") -> SolverResult:
    """Compute u(t) = e^{-iHt} u0 at each requested time.

    Every time is computed directly from t = 0 (never by stepping), so errors
    cannot pile up from one output time to the next.

    Args:
        problem (DiscreteProblem): The grid, H and u0 (see core.py).
        times (np.ndarray): Output times, starting at 0.
        method (str): "expm" (default) or "eigh".

    Returns:
        SolverResult: states[k] is u at times[k].
    """
    times = np.asarray(times, dtype=float)
    check_times(times)
    check_hermitian(problem.H)  # eigh assumes it; expm would silently be non-unitary
    if method not in ("expm", "eigh"):
        raise ValueError(f'method must be "expm" or "eigh", got "{method}"')

    start = time.perf_counter()

    H = problem.H
    u0 = np.array(problem.u0, dtype=complex)
    states = np.zeros((len(times), len(u0)), dtype=complex)

    if method == "expm":
        for k, t in enumerate(times):
            states[k] = expm(-1j * H * t) @ u0

    else:  # "eigh"
        # H = V diag(E) V^dagger. Column V[:, n] is the eigenvector for E[n].
        E, V = eigh(H)

        # Expand u0 in the eigenvectors: c_n = <v_n | u0> = sum_j conj(V[j, n]) * u0[j].
        # This one matrix product is the same as the original loop
        #     for i in range(n): c_n.append(sum(np.conj(eigenvectors[:, i]) * psi_x_0))
        c_n = V.conj().T @ u0

        for k, t in enumerate(times):
            # Each eigenvector just picks up a phase e^{-i E_n t}; then add them back up
            states[k] = V @ (c_n * np.exp(-1j * E * t))

    runtime_s = time.perf_counter() - start

    return SolverResult(
        method="B: exact " + method,
        times=times,
        states=states,
        runtime_s=runtime_s,
        info={"propagator": method},
    )
