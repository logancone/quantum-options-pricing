"""Shared data format and small helpers used by every part of the solver.

Every PDE we handle is turned into the same discrete problem:

    i du/dt = H u        (H is an N x N Hermitian matrix)

The three solvers (A: Crank-Nicolson, B: exact propagator, C: quantum circuit)
all take a DiscreteProblem and return a SolverResult, so their outputs can be
compared directly.
"""

from dataclasses import dataclass, field

import numpy as np


@dataclass
class DiscreteProblem:
    """Everything a solver is allowed to use. Solvers never see the PDE itself."""

    x: np.ndarray  # (N,) grid points on the periodic domain [x_min, x_min + L)
    h: float  # grid spacing, h = L / N
    L: float  # length of the periodic domain
    H: np.ndarray  # (N, N) complex Hermitian matrix; i du/dt = H u
    u0: np.ndarray  # (N,) complex initial condition (not normalized)
    name: str = ""


@dataclass
class SolverResult:
    """What every solver returns."""

    method: str  # "A: Crank-Nicolson" | "B: exact expm" | "C: quantum circuit"
    times: np.ndarray  # (T,) the requested output times, starting at 0
    states: np.ndarray  # (T, N) complex; states[k] is u at times[k]
    runtime_s: float  # wall-clock time of the solve, in seconds
    info: dict = field(default_factory=dict)  # method details: dt, steps, depth, ...


def norm_h(u: np.ndarray, h: float) -> float:
    """Discrete L2 norm: ||u||_h = sqrt(h * sum_j |u_j|^2).

    The factor h makes this approximate the continuous norm sqrt(integral |u|^2 dx),
    so it does not change just because we use more grid points.
    """
    return np.sqrt(h * np.sum(np.abs(u) ** 2))


def rel_error(u: np.ndarray, u_ref: np.ndarray, h: float) -> float:
    """Relative error: ||u - u_ref||_h / ||u_ref||_h."""
    return norm_h(u - u_ref, h) / norm_h(u_ref, h)


def check_hermitian(H: np.ndarray, tol: float = 1e-12) -> None:
    """Raise ValueError unless H = H^dagger (conjugate transpose) to within tol.

    H Hermitian  <=>  e^{-iHt} is unitary  <=>  the evolution conserves the norm.
    """
    max_deviation = np.max(np.abs(H - H.conj().T))
    if max_deviation > tol:
        raise ValueError(
            f"H is not Hermitian (max |H - H^dagger| = {max_deviation:.3e} > {tol:.0e}), "
            "so this PDE is not unitary. For u_t = a u_xx + b u_x + c u this needs "
            "a imaginary constant, b real constant, c(x) imaginary."
        )


def is_circulant(H: np.ndarray) -> bool:
    """True if every column of H is the first column shifted down by j.

    A circulant matrix is what you get from a constant-coefficient stencil on a
    periodic grid. The FFT diagonalizes every circulant matrix exactly.
    """
    N = H.shape[0]
    for j in range(N):
        if not np.allclose(H[:, j], np.roll(H[:, 0], j)):
            return False
    return True


def check_times(times: np.ndarray) -> None:
    """Raise ValueError unless times is 1D, strictly increasing and starts at 0."""
    times = np.asarray(times)
    if times.ndim != 1 or len(times) == 0:
        raise ValueError("times must be a non-empty 1D array")
    if times[0] != 0:
        raise ValueError(f"times must start at 0, got times[0] = {times[0]}")
    if np.any(np.diff(times) <= 0):
        raise ValueError("times must be strictly increasing")
