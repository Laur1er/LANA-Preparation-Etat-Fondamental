from qiskit.quantum_info import SparsePauliOp

from .qubit_annihilation import qubit_annihilation


def simple_qubit_excitation_operator(
    support: tuple[int, ...], num_qubit: int
) -> SparsePauliOp:
    """
    Construit l'opérateur d'excitation de qubit simple T_{a->b} où a est
    le premier indice du support et b le deuxième.
    """
    assert (
        len(support) == 2
    ), "Une excitation simple nécessite 2 éléments dans le support."

    Q_0 = qubit_annihilation(support[0], num_qubit)
    Qt_1 = qubit_annihilation(support[1], num_qubit).adjoint()

    generator = Qt_1 @ Q_0
    qe = generator - generator.adjoint()

    return qe.simplify()


def double_qubit_excitation_operator(
    support: tuple[int, ...], num_qubit: int
) -> SparsePauliOp:
    """
    Construit l'opérateur d'excitation de qubit double T_{ab->cd}

    Args:
        support: (a, b, c, d), les indices de qubits affectés dans le bon ordre.
    """
    assert (
        len(set(support)) == 4
    ), "Une excitation double nécessite 4 éléments dans le support, et aucun doublon."

    Q_a = qubit_annihilation(support[0], num_qubit)
    Q_b = qubit_annihilation(support[1], num_qubit)
    Qt_c = qubit_annihilation(support[2], num_qubit).adjoint()
    Qt_d = qubit_annihilation(support[3], num_qubit).adjoint()

    generator = Q_a @ Q_b @ Qt_c @ Qt_d
    qe = generator - generator.adjoint()

    return qe.simplify()
