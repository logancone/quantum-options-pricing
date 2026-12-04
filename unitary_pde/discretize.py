"""Turn u_t = a(x) u_xx + b(x) u_x + c(x) u into the matrix equation du/dt = A u.

Central differences on a periodic grid:

    u_xx(x_i) ~ (u_{i-1} - 2 u_i + u_{i+1}) / h^2
    u_x(x_i)  ~ (u_{i+1} - u_{i-1}) / (2h)

so row i of A has three nonzero entries (the "stencil"):

    lower = a_i/h^2 - b_i/(2h)      (multiplies u_{i-1})
    diag  = -2 a_i/h^2 + c_i        (multiplies u_i)
    upper = a_i/h^2 + b_i/(2h)      (multiplies u_{i+1})

Then H = iA, which gives the Schrodinger-like form i du/dt = H u.

The row loop in build_A is ported from crank_nicolson.py. The only change is
the boundary: instead of Dirichlet values moved to an `answers` vector, the grid
wraps around (point N-1 is next to point 0), as in free_particle_periodic_ring.py.
"""

from collections.abc import Callable

import numpy as np

from unitary_pde.core import DiscreteProblem, check_hermitian
from unitary_pde.pdes import PDESpec, extract_abc


def build_grid(x_min: float, L: float, n_qubits: int) -> tuple[np.ndarray, float]:
    """Periodic grid on [x_min, x_min + L) with N = 2^n_qubits points.

    The right endpoint x_min + L is NOT included: on a ring it is the same
    point as x_min.
    """
    N = 2**n_qubits
    h = L / N
    x = x_min + h * np.arange(N)
    return x, h


def build_A(x: np.ndarray, h: float, a: Callable, b: Callable, c: Callable) -> np.ndarray:
    """Matrix A with du/dt = A u, from the central-difference stencil (periodic).

    Args:
        x (np.ndarray): The grid points (from build_grid).
        h (float): The grid spacing.
        a (Callable): The a(x) coefficient of u_xx. Takes in one val and returns one val.
        b (Callable): The b(x) coefficient of u_x. Takes in one val and returns one val.
        c (Callable): The c(x) coefficient of u. Takes in one val and returns one val.

    Returns:
        np.ndarray: The (N, N) complex matrix A.
    """
    N = len(x)
    if N < 3:
        # With N < 3, u_{i-1} and u_{i+1} are the same point and the stencil collides
        raise ValueError(f"need at least 3 grid points, got N = {N}")

    equations = []

    # i is the 0-based index (every point is unknown on a ring, so no endpoints are skipped)
    for i in range(N):
        eq = [0.0] * N

        # Stencil coefficients for u_{i-1}, u_i, u_{i+1}
        lower = a(x[i]) / h**2 - b(x[i]) / (2 * h)
        diag = -2 * a(x[i]) / h**2 + c(x[i])
        upper = a(x[i]) / h**2 + b(x[i]) / (2 * h)

        # Left neighbour. For i = 0 it wraps around to the last point, N-1.
        # (Python's eq[i-1] would already do this at i = 0, but writing it out makes it clear.)
        if i == 0:
            eq[-1] = lower
        else:
            eq[i - 1] = lower

        eq[i] = diag

        # Right neighbour. For i = N-1 it wraps around to the first point, 0.
        if i == N - 1:
            eq[0] = upper
        else:
            eq[i + 1] = upper

        equations.append(eq)

    A = np.array(equations, dtype=complex)

    return A


def build_H(x: np.ndarray, h: float, a: Callable, b: Callable, c: Callable) -> np.ndarray:
    """H = iA, so that du/dt = A u becomes i du/dt = H u.

    Raises ValueError if H is not Hermitian (i.e. the PDE is not unitary,
    for example the heat equation u_t = u_xx).
    """
    A = build_A(x, h, a, b, c)
    H = 1j * A
    check_hermitian(H)
    return H


def discretize(spec: PDESpec, n_qubits: int) -> DiscreteProblem:
    """Turn a PDESpec into the DiscreteProblem every solver takes.

    The domain [x_min, x_min + L) comes from the spec, because the spec's
    initial condition and exact solution are written for that domain.
    """
    x, h = build_grid(spec.x_min, spec.L, n_qubits)
    a, b, c = extract_abc(spec)
    H = build_H(x, h, a, b, c)
    u0 = np.array(spec.u0(x), dtype=complex)
    return DiscreteProblem(x=x, h=h, L=spec.L, H=H, u0=u0, name=spec.name)
