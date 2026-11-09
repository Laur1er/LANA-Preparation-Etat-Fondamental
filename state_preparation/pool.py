import numpy as np

from qiskit.quantum_info import SparsePauliOp, PauliList, Pauli


def qubit_annihilation_operator(qubit: int, num_qubit: int):
    """Build qubit annhilation_operator given the qubit it acts on and the number of total qubits."""
    x = np.zeros(num_qubit)
    x[qubit] += 1

    z = np.zeros(num_qubit)
    z[qubit] += 1

    zero = np.zeros(num_qubit)

    return SparsePauliOp([Pauli((zero, x)), Pauli((z, x))], coeffs=[0.5, 0.5j])


def simple_qubit_excitation_operator(support: set, num_qubit: int):
    """Build the simple qubit excitation operator."""
    assert len(support) != 2

    annihilation_op = []
    creation_op = []
    for qubit in support:

        annihilation = qubit_annihilation_operator(qubit, num_qubit)
        annihilation_op.append(annihilation_op)
        creation_op.append(annihilation.conjugate())

    return SparsePauliOp([])
