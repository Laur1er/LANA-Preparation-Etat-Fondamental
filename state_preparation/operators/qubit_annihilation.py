import numpy as np
from qiskit.quantum_info import SparsePauliOp, Pauli


def qubit_annihilation(qubit: int, num_qubit: int):
    """Build the qubit annhilation operator given the qubit it acts on and the number of total qubits."""
    pauli_x = np.zeros(num_qubit)
    pauli_x[qubit] += 1

    pauli_z = np.zeros(num_qubit)
    pauli_z[qubit] += 1

    zero = np.zeros(num_qubit)

    return SparsePauliOp(
        [Pauli((zero, pauli_x)), Pauli((pauli_z, pauli_x))], coeffs=[0.5, 0.5j]
    )
