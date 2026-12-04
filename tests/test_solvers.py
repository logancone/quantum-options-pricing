"""Checks for the three solvers (A: Crank-Nicolson, B: exact, C: quantum).

Until Phase 3, the test problem is built from hand-written advection lambdas.
"""

import numpy as np
import pytest
from scipy.linalg import expm

from unitary_pde.core import DiscreteProblem, norm_h, rel_error
from unitary_pde.discretize import build_grid, build_H
from unitary_pde.solvers import crank_nicolson


def advection_problem(n_qubits=6, v=2.0, L=10.0, x_min=0.0):
    """Advection u_t = -v u_x with a Gaussian bump at the middle of the ring."""
    x, h = build_grid(x_min, L, n_qubits)
    H = build_H(x, h, lambda x: 0.0, lambda x: -v, lambda x: 0.0)
    x_c = x_min + L / 2
    w = L / 16
    u0 = np.exp(-((x - x_c) ** 2) / (2 * w**2)).astype(complex)
    return DiscreteProblem(x=x, h=h, L=L, H=H, u0=u0, name="advection")


# ---------------------------------------------------------------- A: Crank-Nicolson


def test_cn_conserves_norm():
    problem = advection_problem()
    dt = 0.005
    times = np.array([0.0, 1000 * dt])  # 1000 steps
    result = crank_nicolson.solve(problem, times, dt)
    assert result.info["steps"] == 1000

    norm0 = norm_h(problem.u0, problem.h)
    drift = abs(norm_h(result.states[-1], problem.h) - norm0) / norm0
    assert drift < 1e-12


def test_cn_error_is_second_order_in_dt():
    # Halving dt should cut the error (vs the exact e^{-iHt} u0 on the same grid) by ~4x
    problem = advection_problem()
    t = 1.25
    exact = expm(-1j * problem.H * t) @ problem.u0

    errors = []
    for dt in (0.025, 0.0125, 0.00625):
        result = crank_nicolson.solve(problem, np.array([0.0, t]), dt)
        errors.append(rel_error(result.states[-1], exact, problem.h))

    for k in range(len(errors) - 1):
        ratio = errors[k] / errors[k + 1]
        assert 3.5 < ratio < 4.5, f"errors {errors}, ratio {ratio}"


def test_cn_saves_requested_times():
    problem = advection_problem()
    times = np.linspace(0, 3, 7)  # 0, 0.5, ..., 3
    result = crank_nicolson.solve(problem, times, dt=0.005)
    assert result.states.shape == (7, len(problem.x))
    assert np.array_equal(result.states[0], problem.u0)
    # Saving at t = 0.5 must equal a separate run that stops at 0.5
    short = crank_nicolson.solve(problem, np.array([0.0, 0.5]), dt=0.005)
    assert np.allclose(result.states[1], short.states[-1], atol=1e-14)


def test_cn_rejects_time_that_is_not_multiple_of_dt():
    problem = advection_problem()
    with pytest.raises(ValueError, match="t = 0.123"):
        crank_nicolson.solve(problem, np.array([0.0, 0.123]), dt=0.01)
