"""Turn u_t = a(x) u_xx + b(x) u_x + c(x) u into i du/dt = H u on a periodic grid.

Central differences, u_xx ~ (u_{i-1} - 2u_i + u_{i+1}) / h^2 and u_x ~ (u_{i+1} - u_{i-1}) / (2h),
give du/dt = A u with three entries per row of A. Then H = iA.
"""

from dataclasses import dataclass

import numpy as np

from unitary_pde.pdes import PDESpec, extract_abc


@dataclass
class DiscreteProblem:
    """Everything a solver uses. Solvers never see the PDE itself."""

    x: np.ndarray  # (N,) grid points on [x_min, x_min + L)
    H: np.ndarray  # (N, N) Hermitian matrix; i du/dt = H u
    u0: np.ndarray  # (N,) complex initial condition


def discretize(spec: PDESpec, n_qubits: int) -> DiscreteProblem:
    N = 2**n_qubits
    h = spec.L / N
    x = spec.x_min + h * np.arange(N)  # x_min + L is left out: on a ring it is x_min
    a, b, c = (f(x) for f in extract_abc(spec))

    A = np.zeros((N, N), dtype=complex)
    for i in range(N):
        A[i, i - 1] = a[i] / h**2 - b[i] / (
            2 * h
        )  # u_{i-1}; at i = 0, index -1 wraps to N-1
        A[i, i] = -2 * a[i] / h**2 + c[i]  # u_i
        A[i, (i + 1) % N] = a[i] / h**2 + b[i] / (
            2 * h
        )  # u_{i+1}; at i = N-1 wraps to 0

    return DiscreteProblem(x=x, H=1j * A, u0=np.array(spec.u0(x), dtype=complex))
