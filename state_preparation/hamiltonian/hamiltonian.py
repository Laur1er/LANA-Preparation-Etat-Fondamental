import numpy as np
from numpy.typing import NDArray
from qiskit.quantum_info import Pauli, SparsePauliOp, Operator, PauliList
from qiskit.quantum_info.operators.symplectic.base_pauli import BasePauli
from qiskit.quantum_info.operators.symplectic.clifford import Clifford
from qiskit.quantum_info.operators.symplectic.pauli import Pauli


def build_one_body_qubit_hamiltonian(
    one_body: NDArray[np.complex128],
    annihilation_operators: SparsePauliOp,
    creation_operators: SparsePauliOp,
) -> SparsePauliOp:
    """
    Convert a one body fermionic Hamiltonian (square matrix) into a qubit Hamiltonian (SparsePauliOp) given the annihilation and creation operators (SparsePauliOp)
    Taken from BSQ101 VQE project.

    Args:
        one_body (NDArray[np.complex128]): The matrix for the one body Hamiltonian
        annihilation_operators (SparsePauliOp): Sum of two Pauli strings
        creation_operators (SparsePauliOp): Sum of two Pauli strings (adjoint of annihilation_operators)

    Returns:
        SparsePauliOp: The one body Hamiltonian as a sum of Pauli strings
    """

    num_qubits = annihilation_operators[0].num_qubits
    one_body_qubit_hamiltonian = SparsePauliOp(Pauli("I" * num_qubits), 0)

    for i, j in zip(*one_body.nonzero()):
        one_body_qubit_hamiltonian += one_body[i, j] * creation_operators[i].compose(
            annihilation_operators[j]
        )

    return one_body_qubit_hamiltonian


def build_two_body_qubit_hamiltonian(
    two_body: NDArray[np.complex128],
    annihilation_operators: SparsePauliOp,
    creation_operators: SparsePauliOp,
) -> SparsePauliOp:
    """
    Convert a two body fermionic Hamiltonian (four dimensions square array) into a qubit Hamiltonian (SparsePauliOp) given the annihilation and creation operators (SparsePauliOp)
    Taken from BSQ101 VQE project.

    Args:
        one_body (NDArray[np.complex128]): The array for the two body Hamiltonian
        annihilation_operators (SparsePauliOp): Sum of two Pauli strings
        creation_operators (SparsePauliOp): Sum of two Pauli strings (adjoint of annihilation_operators)

    Returns:
        SparsePauliOp: The two body Hamiltonian as a sum of Pauli strings
    """

    num_qubits = annihilation_operators[0].num_qubits
    two_body_qubit_hamiltonian = SparsePauliOp(Pauli("I" * num_qubits), 0)

    for i, j, k, l in zip(*two_body.nonzero()):
        two_body_qubit_hamiltonian += two_body[i, j, k, l] * creation_operators[
            i
        ].compose(
            creation_operators[j].compose(
                annihilation_operators[k].compose(annihilation_operators[l])
            )
        )
    two_body_qubit_hamiltonian = two_body_qubit_hamiltonian.simplify()

    return two_body_qubit_hamiltonian


def build_qubit_hamiltonian(
    one_body: NDArray[np.complex128],
    two_body: NDArray[np.complex128],
    annihilation_operators: SparsePauliOp,
    creation_operators: SparsePauliOp,
) -> SparsePauliOp:
    """
    Build a qubit Hamiltonian from the one body and two body fermionic Hamiltonians.
    Taken from BSQ101 VQE project.

    Args:
        one_body (NDArray[np.complex128]): The matrix for the one body Hamiltonian
        two_body (NDArray[np.complex128]): The array for the two body Hamiltonian
        annihilation_operators (SparsePauliOp): Sum of two Pauli strings
        creation_operators (SparsePauliOp): Sum of two Pauli strings (adjoint of annihilation_operators)

    Returns:
        SparsePauliOp: The total Hamiltonian as a sum of Pauli strings
    """

    one_body_qubit_hamiltonian = build_one_body_qubit_hamiltonian(
        one_body, annihilation_operators, creation_operators
    )
    two_body_qubit_hamiltonian = build_two_body_qubit_hamiltonian(
        two_body, annihilation_operators, creation_operators
    )

    qubit_hamiltonian = one_body_qubit_hamiltonian + 0.5 * two_body_qubit_hamiltonian
    qubit_hamiltonian = qubit_hamiltonian.simplify()

    return qubit_hamiltonian
