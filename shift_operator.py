from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector, Operator

import numpy as np

num_qubits = 6
qc = QuantumCircuit(num_qubits)

# Adds controlled-x gates iteratively
for i in range(num_qubits-1, 0, -1):
    qc.mcx(list(range(0,i)), i)
    
# Final flip gate
qc.x(0)
    
print(qc.draw())

q_state = Statevector.from_instruction(qc).data

np_matrix = np.array(Operator(qc).data)
initial_state = np.zeros(2**num_qubits, dtype=complex)
initial_state[0] = 1

np_state = np_matrix @ initial_state

print(f"Do they match?: {np.allclose(q_state, np_state)}")