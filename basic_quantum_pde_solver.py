import matplotlib.pyplot as plt
import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import DiagonalGate, QFTGate
from qiskit.quantum_info import Operator, Statevector

L = 10
n = 6
N = 2**n

c = 2  # advection speed

t = 10  # goal t
x = np.linspace(0, L, N, endpoint=False)
k = 2 * np.pi * np.fft.fftfreq(N, d=L / N)

x_c = L / 2
w = L / 16

psi_0 = np.exp(-((x - x_c) ** 2) / (2 * w**2))
psi_0 = psi_0.astype(complex)
psi_0 = psi_0 / np.linalg.norm(psi_0)

qc = QuantumCircuit(n)
qc.append(QFTGate(n), range(n))
qc.append(DiagonalGate(np.power(np.e, (-1j * c * k * t)).tolist()), range(n))
qc.append(QFTGate(n).inverse(), range(n))

sv = Statevector(psi_0)
sv_out = sv.evolve(qc)
arr = sv_out.data

M = Operator(QFTGate(n)).data  # the gate's full 64×64 matrix
# np.allclose(M @ v, np.fft.fft(v, norm="ortho"))
# np.allclose(M @ v, np.fft.ifft(v, norm="ortho"))

print(M)
