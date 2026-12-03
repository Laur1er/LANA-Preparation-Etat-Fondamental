import numpy as np
from qiskit.quantum_info import SparsePauliOp, Pauli


def qubit_annihilation(qubit: int, num_qubit: int):
    """
    Construit l'opérateur d'annihilation de qubit Q = (X + iY) / 2 = |0><1|
    sur un qubit donné.

    Contrairement à l'opérateur fermionique, il n'a pas de chaîne de Z
    (pas de Jordan-Wigner).

    Args:
        qubit: l'indice du qubit sur lequel l'opérateur agit.
        num_qubit: le nombre total de qubits.

    Retour:
        Le SparsePauliOp de Q.
    """
    pauli_x = np.zeros(num_qubit)
    pauli_x[qubit] += 1

    pauli_z = np.zeros(num_qubit)
    pauli_z[qubit] += 1

    zero = np.zeros(num_qubit)

    return SparsePauliOp(
        [Pauli((zero, pauli_x)), Pauli((pauli_z, pauli_x))], coeffs=[0.5, 0.5j]
    )
