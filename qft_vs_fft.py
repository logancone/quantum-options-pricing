from qiskit.circuit.library import QFTGate
from qiskit.quantum_info import Operator, Statevector

import numpy as np

num_qubits = 7

# Quantum
qc = QFTGate(num_qubits=num_qubits)
qc_matrix = np.array(Operator(qc).data)


# Numpy (goes thru each column of id matrix applying fft to get every state in matrix)
id_matrix = np.eye(2**num_qubits)
np_matrix = np.column_stack([
    np.fft.fft(id_matrix[:, i])
    for i in range(2**num_qubits)
])

np.set_printoptions(precision=10, suppress=True)

# The main diff is np is equal to:
# Complex conj of qc_matrix multiplied by factor of sqrt(2^num_qubits)
print(f"Do they match?: {np.allclose(np.conj(qc_matrix)*np.sqrt(2**num_qubits), np_matrix)}")


