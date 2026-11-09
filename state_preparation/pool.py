import numpy as np
import itertools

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
    assert len(support) == 2

    annihilation0 = qubit_annihilation_operator(support[0], num_qubit)
    annihilation1 = qubit_annihilation_operator(support[1], num_qubit)

    return annihilation0.conjugate().transpose().compose(
        annihilation1
    ) - annihilation1.conjugate().transpose().compose(annihilation0)


def construct_pool(hamiltonian: SparsePauliOp):
    """Constructs the pool. Pour l'instan, seulement les excitations simples."""
    pool = []
    num_qubits = hamiltonian.num_qubits

    # Opérateurs excitation pour spin-orbitales up
    for two_qubit_support_up in itertools.combinations(np.arange(0, num_qubits, 2), 2):
        pool.append(simple_qubit_excitation_operator(two_qubit_support_up, num_qubits))

    # Opérateurs excitation pour spin-orbitales down
    for two_qubit_support_down in itertools.combinations(
        np.arange(1, num_qubits, 2), 2
    ):
        pool.append(
            simple_qubit_excitation_operator(two_qubit_support_down, num_qubits)
        )

    return pool


def get_commutators(hamiltonian: SparsePauliOp, pool: list[SparsePauliOp]):
    """Returns the commutator to be measured for each operators in the pool."""
    commutators = []
    for op in pool:
        commutators.append(hamiltonian.compose(op) - op.compose(hamiltonian))

    return commutators
