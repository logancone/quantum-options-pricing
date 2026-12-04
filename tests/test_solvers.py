"""Checks for the three solvers (A: Crank-Nicolson, B: exact, C: quantum).

Test problems come from the SymPy PDEs in pdes.py, discretized once.
"""

import numpy as np
import pytest
import sympy as sp

from unitary_pde import pdes
from unitary_pde.core import norm_h, rel_error
from unitary_pde.discretize import discretize
from qiskit.circuit.library import QFTGate
from qiskit.quantum_info import Operator

from unitary_pde.solvers import crank_nicolson, exact_propagator, quantum_circuit


def advection_problem(n_qubits=6, v=2.0, L=10.0, x_min=0.0):
    """Advection u_t = -v u_x with a Gaussian bump at the middle of the ring."""
    return discretize(pdes.advection(v=v, L=L, x_min=x_min), n_qubits)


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
    # Halving dt should cut the error (vs method B, e^{-iHt} u0 on the same grid) by ~4x
    problem = advection_problem()
    t = 1.25
    exact = exact_propagator.solve(problem, np.array([0.0, t])).states[-1]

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


# ---------------------------------------------------------------- B: exact propagator


def test_exact_expm_matches_eigh():
    problem = advection_problem()
    times = np.linspace(0, 3, 7)
    by_expm = exact_propagator.solve(problem, times, method="expm")
    by_eigh = exact_propagator.solve(problem, times, method="eigh")
    assert np.max(np.abs(by_expm.states - by_eigh.states)) < 1e-10
    assert by_expm.method == "B: exact expm"
    assert by_eigh.info == {"propagator": "eigh"}


def test_exact_advection_moves_right():
    # u_t = -v u_x moves the bump RIGHT: peak at x_c + v t (mod L)
    v, L = 2.0, 10.0
    problem = advection_problem(v=v, L=L)
    t = 1.25
    u = exact_propagator.solve(problem, np.array([0.0, t])).states[-1]
    x_peak = problem.x[np.argmax(np.abs(u))]
    expected = (L / 2 + v * t) % L  # = 7.5; moving left would give 2.5
    assert abs(x_peak - expected) <= problem.h


def test_exact_conserves_norm():
    problem = advection_problem()
    result = exact_propagator.solve(problem, np.linspace(0, 3, 7))
    norm0 = norm_h(problem.u0, problem.h)
    for u in result.states:
        assert abs(norm_h(u, problem.h) - norm0) / norm0 < 1e-12


# ---------------------------------------------------------------- C: quantum circuit


def test_qiskit_qft_is_numpy_ifft():
    # The whole circuit depends on this convention, so check it first
    M = Operator(QFTGate(3)).data
    assert np.allclose(M, np.fft.ifft(np.eye(8), norm="ortho", axis=0))


def test_quantum_matches_exact():
    # Include t = 1.25 and avoid v t = 0 (mod L), which would hide a direction bug
    problem = advection_problem()
    times = np.array([0.0, 0.3, 1.25, 2.0, 3.7])
    quantum = quantum_circuit.solve(problem, times)
    exact = exact_propagator.solve(problem, times)
    assert np.max(np.abs(quantum.states - exact.states)) < 1e-10
    assert quantum.info["n_qubits"] == 6


def test_quantum_free_particle_matches_exact():
    problem = discretize(pdes.free_particle(), n_qubits=7)
    times = np.array([0.0, 0.7, 2.0])
    quantum = quantum_circuit.solve(problem, times)
    exact = exact_propagator.solve(problem, times)
    assert np.max(np.abs(quantum.states - exact.states)) < 1e-10


def test_quantum_rejects_non_circulant_H():
    # psi_t = (i/2) psi_xx - i x psi, i.e. c(x) = -i x: still Hermitian, but no longer circulant
    x, t = sp.symbols("x t", real=True)
    psi = sp.Function("psi")(x, t)
    equation = sp.Eq(sp.Derivative(psi, t), sp.I / 2 * sp.Derivative(psi, (x, 2)) - sp.I * x * psi)
    spec = pdes.PDESpec(name="linear potential", equation=equation, u=psi, params={}, u0=np.ones_like)
    problem = discretize(spec, n_qubits=4)
    with pytest.raises(NotImplementedError, match="non-circulant"):
        quantum_circuit.solve(problem, np.array([0.0, 1.0]))
