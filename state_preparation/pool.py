import numpy as np
from itertools import product, combinations

from qiskit.quantum_info import SparsePauliOp, PauliList, Pauli


def qubit_annihilation_operator(qubit: int, num_qubit: int):
    """Build qubit annhilation_operator given the qubit it acts on and the number of total qubits."""
    x = np.zeros(num_qubit)
    x[qubit] += 1

    z = np.zeros(num_qubit)
    z[qubit] += 1

    zero = np.zeros(num_qubit)

    return SparsePauliOp([Pauli((zero, x)), Pauli((z, x))], coeffs=[0.5, 0.5j])


def simple_qubit_excitation_operator(support: set, num_qubit: int) -> SparsePauliOp:
    """Build the simple qubit excitation operator."""
    assert len(support) == 2

    annihilation0 = qubit_annihilation_operator(support[0], num_qubit)
    annihilation1 = qubit_annihilation_operator(support[1], num_qubit)

    return annihilation0.conjugate().transpose().compose(
        annihilation1
    ) - annihilation1.conjugate().transpose().compose(annihilation0)


def double_qubit_excitation_operators_diff_support(
    support: set, num_qubit: int
) -> list[SparsePauliOp]:
    """Build the double excitation operators for a support of two type of spin (a1b1a2b2)."""
    assert len(support) == 4

    annihilation0 = qubit_annihilation_operator(support[0], num_qubit)
    annihilation1 = qubit_annihilation_operator(support[1], num_qubit)
    annihilation2 = qubit_annihilation_operator(support[2], num_qubit)
    annihilation3 = qubit_annihilation_operator(support[3], num_qubit)

    creation0 = annihilation0.conjugate().transpose()
    creation1 = annihilation1.conjugate().transpose()
    creation2 = annihilation2.conjugate().transpose()
    creation3 = annihilation3.conjugate().transpose()

    first = creation2.compose(creation3).compose(annihilation0).compose(
        annihilation1
    ) - creation0.compose(creation1).compose(annihilation3).compose(annihilation2)

    second = creation0.compose(creation3).compose(annihilation2).compose(
        annihilation1
    ) - creation1.compose(creation2).compose(annihilation3).compose(annihilation0)

    return [first, second]


def construct_pool(hamiltonian: SparsePauliOp):
    """Constructs the pool. Pour l'instant, seulement les excitations simples."""
    pool = []
    num_qubit = hamiltonian.num_qubits

    # Opérateurs excitation pour spin-orbitales up
    for two_qubit_support_up in combinations(np.arange(0, num_qubit, 2), 2):
        pool.append(
            simple_qubit_excitation_operator(two_qubit_support_up, num_qubit).simplify()
        )

    # Opérateurs excitation pour spin-orbitales down
    for two_qubit_support_down in combinations(np.arange(1, num_qubit, 2), 2):
        pool.append(
            simple_qubit_excitation_operator(
                two_qubit_support_down, num_qubit
            ).simplify()
        )

    # Operateurs d'excitation double pour support de deux spins. (|a1, b1, a2, b2>)
    up = range(0, num_qubit, 2)
    down = range(1, num_qubit, 2)
    supports = [
        (a1, b1, a2, b2)
        for (a1, a2), (b1, b2) in product(combinations(up, 2), combinations(down, 2))
    ]
    for support in supports:
        first, double = double_qubit_excitation_operators_diff_support(
            support, num_qubit
        )
        pool.append(first.simplify())
        pool.append(double.simplify())

    return pool


def get_commutators(hamiltonian: SparsePauliOp, pool: list[SparsePauliOp]):
    """Returns the commutator to be measured for each operators in the pool."""
    commutators = []
    for op in pool:
        commutators.append((hamiltonian @ op) - (op @ hamiltonian))

    return commutators
