import numpy as np

from qiskit.quantum_info import SparsePauliOp


def qubit_creation_operators(qubit_index: int):
    """Returns the qubit creation annihilator for this qubit."""
    pass


def qubit_excitation_operator(support: set) -> list[SparsePauliOp]:
    """Returns all the qubits excitation operators given a support of either 2 or 4 orbitals."""
    pass
