"""Method C: a quantum circuit that applies e^{-iHt}, simulated as a statevector.

A circulant H is diagonalized by the DFT: e^{-iHt} u = ifft(e^{-i lam t} * fft(u)),
lam = fft(H[:, 0]). Qiskit's QFTGate is np.fft.ifft(., norm="ortho"), so the circuit is

    QFTGate(n).inverse()  ->  DiagonalGate(e^{-i lam t})  ->  QFTGate(n)

Only circulant H (constant coefficients) is supported.
"""

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import DiagonalGate, QFTGate
from qiskit.quantum_info import Statevector


def is_circulant(H):
    """True if every column of H is the first column shifted down by its index."""
    return all(np.allclose(H[:, j], np.roll(H[:, 0], j)) for j in range(H.shape[0]))


def build_circuit(lam, t, n):
    qc = QuantumCircuit(n)
    qc.append(QFTGate(n).inverse(), range(n))  # = np.fft.fft
    qc.append(DiagonalGate(list(np.exp(-1j * lam * t))), range(n))
    qc.append(QFTGate(n), range(n))  # = np.fft.ifft
    return qc


def solve(problem, times):
    """states[k] is u at times[k]."""
    n = int(np.log2(len(problem.u0)))
    lam = np.fft.fft(problem.H[:, 0]).real  # eigenvalues of H (real: H is Hermitian)
    norm0 = np.linalg.norm(
        problem.u0
    )  # a quantum state has norm 1: divide, then multiply back
    sv = Statevector(problem.u0 / norm0)
    return np.array([sv.evolve(build_circuit(lam, t, n)).data * norm0 for t in times])
