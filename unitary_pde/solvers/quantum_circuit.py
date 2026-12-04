"""Method C: a quantum circuit that applies e^{-iHt}, simulated as a statevector.

Why this works:
  On a periodic grid, a constant-coefficient stencil gives a *circulant* H
  (each column is the column before it shifted down by one). Every circulant
  matrix is diagonalized by the discrete Fourier transform:

      H = F^{-1} diag(lam) F,    lam = np.fft.fft(H[:, 0])

  so e^{-iHt} = F^{-1} diag(e^{-i lam t}) F. In code:
      e^{-iHt} u = ifft( e^{-i lam t} * fft(u) )

Qiskit's QFTGate(n) is np.fft.ifft(., norm="ortho") (checked in the tests), so
"fft" is QFTGate(n).inverse() and "ifft" is QFTGate(n). The circuit is:

      QFTGate(n).inverse()  ->  DiagonalGate(e^{-i lam t})  ->  QFTGate(n)

(The "ortho" normalizations of the two transforms cancel.)

Ported from basic_quantum_pde_solver.py, with three fixes:
  1. The old circuit had QFT and QFT^{-1} swapped, which runs advection backwards.
     That was hidden because v t = 20 = 2L there, so the bump ended where it started.
  2. The phases use lam from H (the finite-difference H, the same one A and B use),
     not the exact spectral speeds v k. So C must match B to rounding.
  3. Removed unused `arr`, the matrix print and the matplotlib import.

Only circulant H is supported. A position-dependent potential V(x) breaks that and
would need split-step / Trotterization (not implemented).
"""

import time

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import DiagonalGate, QFTGate
from qiskit.quantum_info import Statevector

from unitary_pde.core import DiscreteProblem, SolverResult, check_hermitian, check_times, is_circulant


def eigenvalues_from_H(H: np.ndarray) -> np.ndarray:
    """Eigenvalues of a circulant Hermitian H, in FFT order: lam = fft(first column).

    lam[j] is the eigenvalue for the Fourier mode e^{i k_j x}, i.e. the j-th
    output of np.fft.fft. They are real because H is Hermitian.
    """
    lam = np.fft.fft(H[:, 0])
    if np.max(np.abs(lam.imag)) > 1e-10:
        raise ValueError(f"eigenvalues have imaginary part {np.max(np.abs(lam.imag)):.2e}")
    return lam.real


def build_circuit(lam: np.ndarray, t: float, n: int) -> QuantumCircuit:
    """The n-qubit circuit that applies e^{-iHt}: QFT^{-1}, phases, QFT."""
    qc = QuantumCircuit(n)
    qc.append(QFTGate(n).inverse(), range(n))  # = np.fft.fft  (into Fourier space)
    qc.append(DiagonalGate(list(np.exp(-1j * lam * t))), range(n))  # each mode gets e^{-i lam t}
    qc.append(QFTGate(n), range(n))  # = np.fft.ifft (back to position space)
    return qc


def solve(problem: DiscreteProblem, times: np.ndarray) -> SolverResult:
    """Evolve u0 with one quantum circuit per output time (statevector simulation).

    Args:
        problem (DiscreteProblem): The grid, H and u0 (see core.py). H must be circulant.
        times (np.ndarray): Output times, starting at 0.

    Returns:
        SolverResult: states[k] is u at times[k].
    """
    times = np.asarray(times, dtype=float)
    check_times(times)

    H = problem.H
    N = H.shape[0]

    # 1. Checks: N = 2^n (n qubits hold N amplitudes), H Hermitian, H circulant
    n = int(np.log2(N))
    if 2**n != N:
        raise ValueError(f"N = {N} is not a power of 2, so it can't be stored in qubits")
    check_hermitian(H)
    if not is_circulant(H):
        raise NotImplementedError("non-circulant H needs split-step/Trotterization; not implemented")

    start = time.perf_counter()

    # 2. Eigenvalues of H, straight from H (not from a formula for this particular PDE)
    lam = eigenvalues_from_H(H)

    # 3. Amplitude encoding: a quantum state must have norm 1, so remember the norm and divide by it
    u0 = np.array(problem.u0, dtype=complex)
    norm0 = np.linalg.norm(u0)
    sv = Statevector(u0 / norm0)

    states = np.zeros((len(times), N), dtype=complex)
    qc = None
    for k, t in enumerate(times):
        # 4. One circuit per time, built directly for t (no stepping)
        qc = build_circuit(lam, t, n)

        # 5. Simulate, then undo the normalization (unitary evolution keeps the norm = norm0)
        states[k] = sv.evolve(qc).data * norm0

    runtime_s = time.perf_counter() - start

    # 6. Circuit size, measured on the last circuit after breaking it into basic gates
    #    (single-qubit "u" rotations and two-qubit "cx" CNOTs)
    compiled = transpile(qc, basis_gates=["u", "cx"])
    info = {
        "n_qubits": n,
        "depth": compiled.depth(),
        "gate_counts": dict(compiled.count_ops()),
    }

    return SolverResult(
        method="C: quantum circuit",
        times=times,
        states=states,
        runtime_s=runtime_s,
        info=info,
    )
