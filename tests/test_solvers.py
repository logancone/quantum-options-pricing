"""The three solvers agree: C = B to rounding, A -> B like dt^2."""

import numpy as np
import pytest
from qiskit.circuit.library import QFTGate
from qiskit.quantum_info import Operator

from compare import rel_error
from unitary_pde import pdes
from unitary_pde.discretize import discretize
from unitary_pde.solvers import crank_nicolson, exact_propagator, quantum_circuit


def test_qiskit_qft_is_numpy_ifft():
    # The circuit in method C depends on this convention
    M = Operator(QFTGate(3)).data
    assert np.allclose(M, np.fft.ifft(np.eye(8), norm="ortho", axis=0))


@pytest.mark.parametrize("spec, n_qubits", [(pdes.advection(), 6), (pdes.free_particle(), 7)])
def test_quantum_matches_exact(spec, n_qubits):
    # t = 1.25 avoids v t = 0 (mod L), which would hide a direction bug
    problem = discretize(spec, n_qubits)
    times = np.array([0.0, 0.3, 1.25, 2.0])
    assert np.max(np.abs(quantum_circuit.solve(problem, times) - exact_propagator.solve(problem, times))) < 1e-10


def test_exact_advection_moves_right():
    problem = discretize(pdes.advection(v=2.0, L=10.0), 6)
    u = exact_propagator.solve(problem, [1.25])[-1]
    assert abs(problem.x[np.argmax(np.abs(u))] - 7.5) < 0.2  # 5 + v t; moving left would give 2.5


def test_cn_error_is_second_order_in_dt():
    problem = discretize(pdes.advection(), 6)
    exact = exact_propagator.solve(problem, [1.25])[-1]
    errors = [rel_error(crank_nicolson.solve(problem, [1.25], dt)[-1], exact) for dt in (0.025, 0.0125, 0.00625)]
    for k in range(len(errors) - 1):
        assert 3.5 < errors[k] / errors[k + 1] < 4.5
