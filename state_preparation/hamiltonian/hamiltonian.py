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
    Convertit l'hamiltonien fermionique à un corps (matrice carrée h_pq) en
    hamiltonien qubit, à partir des opérateurs d'annihilation et de création.
    Repris du projet VQE de BSQ101.

    Args:
        one_body (NDArray[np.complex128]): la matrice h_pq de l'hamiltonien à un corps.
        annihilation_operators (SparsePauliOp): les opérateurs d'annihilation, chacun
            une somme de deux chaînes de Pauli.
        creation_operators (SparsePauliOp): les opérateurs de création (adjoints des
            opérateurs d'annihilation).

    Retour:
        SparsePauliOp: l'hamiltonien à un corps en somme de chaînes de Pauli.
    """

    num_qubits = annihilation_operators[0].num_qubits
    one_body_qubit_hamiltonian = SparsePauliOp(Pauli("I" * num_qubits), 0)

    for i, j in zip(*one_body.nonzero()):
        one_body_qubit_hamiltonian += one_body[i, j] * (
            creation_operators[i] @ annihilation_operators[j]
        )

    return one_body_qubit_hamiltonian


def build_two_body_qubit_hamiltonian(
    two_body: NDArray[np.complex128],
    annihilation_operators: SparsePauliOp,
    creation_operators: SparsePauliOp,
) -> SparsePauliOp:
    """
    Convertit l'hamiltonien fermionique à deux corps (tenseur h_pqrs à 4 indices)
    en hamiltonien qubit, à partir des opérateurs d'annihilation et de création.
    Repris du projet VQE de BSQ101.

    Args:
        two_body (NDArray[np.complex128]): le tenseur h_pqrs de l'hamiltonien à deux corps.
        annihilation_operators (SparsePauliOp): les opérateurs d'annihilation, chacun
            une somme de deux chaînes de Pauli.
        creation_operators (SparsePauliOp): les opérateurs de création (adjoints des
            opérateurs d'annihilation).

    Retour:
        SparsePauliOp: l'hamiltonien à deux corps en somme de chaînes de Pauli.
    """

    num_qubits = annihilation_operators[0].num_qubits
    two_body_qubit_hamiltonian = SparsePauliOp(Pauli("I" * num_qubits), 0)

    for i, j, k, l in zip(*two_body.nonzero()):
        two_body_qubit_hamiltonian += (
            two_body[i, j, k, l]
            * creation_operators[i]
            @ creation_operators[j]
            @ annihilation_operators[l]
            @ annihilation_operators[k]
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
    Construit l'hamiltonien qubit total à partir des hamiltoniens fermioniques
    à un et à deux corps : H = h_pq + 1/2 h_pqrs.
    Repris du projet VQE de BSQ101.

    Args:
        one_body (NDArray[np.complex128]): la matrice h_pq de l'hamiltonien à un corps.
        two_body (NDArray[np.complex128]): le tenseur h_pqrs de l'hamiltonien à deux corps.
        annihilation_operators (SparsePauliOp): les opérateurs d'annihilation, chacun
            une somme de deux chaînes de Pauli.
        creation_operators (SparsePauliOp): les opérateurs de création (adjoints des
            opérateurs d'annihilation).

    Retour:
        SparsePauliOp: l'hamiltonien total en somme de chaînes de Pauli.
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
