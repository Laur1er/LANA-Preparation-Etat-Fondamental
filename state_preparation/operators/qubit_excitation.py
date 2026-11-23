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
    Q_1 = qubit_annihilation(support[1], num_qubit)

    qe_0_1 = Q_1.conjugate().transpose() @ Q_0 - Q_0.conjugate().transpose() @ Q_1
    return qe_0_1.simplify()


def double_qubit_excitation_operator_01_23(
    support: tuple[int, ...], num_qubit: int
) -> SparsePauliOp:
    """
    Construit l'opérateur d'excitation de qubit double T_{01->23}
    """
    assert (
        len(support) == 4
    ), "Une excitation double nécessite 4 éléments dans le support."

    Q_0 = qubit_annihilation(support[0], num_qubit)
    Q_1 = qubit_annihilation(support[1], num_qubit)
    Q_2 = qubit_annihilation(support[2], num_qubit)
    Q_3 = qubit_annihilation(support[3], num_qubit)

    Qt_0 = Q_0.conjugate().transpose()
    Qt_1 = Q_1.conjugate().transpose()
    Qt_2 = Q_2.conjugate().transpose()
    Qt_3 = Q_3.conjugate().transpose()

    qe_01_23 = Qt_2 @ Qt_3 @ Q_0 @ Q_1 - Qt_0 @ Qt_1 @ Q_2 @ Q_3

    return qe_01_23.simplify()


def double_qubit_excitation_operator_02_13(
    support: tuple[int, ...], num_qubit: int
) -> SparsePauliOp:
    """
    Construit l'opérateur d'excitation de qubit double T_{02->13}
    """
    assert (
        len(support) == 4
    ), "Une excitation double nécessite 4 éléments dans le support."

    Q_0 = qubit_annihilation(support[0], num_qubit)
    Q_1 = qubit_annihilation(support[1], num_qubit)
    Q_2 = qubit_annihilation(support[2], num_qubit)
    Q_3 = qubit_annihilation(support[3], num_qubit)

    Qt_0 = Q_0.conjugate().transpose()
    Qt_1 = Q_1.conjugate().transpose()
    Qt_2 = Q_2.conjugate().transpose()
    Qt_3 = Q_3.conjugate().transpose()

    qe_02_13 = Qt_1 @ Qt_3 @ Q_0 @ Q_2 - Qt_0 @ Qt_2 @ Q_1 @ Q_3

    return qe_02_13.simplify()


def double_qubit_excitation_operator_03_21(
    support: tuple[int, ...], num_qubit: int
) -> SparsePauliOp:
    """
    Construit l'opérateur d'excitation de qubit double T_{03->21}
    """
    assert (
        len(support) == 4
    ), "Une excitation double nécessite 4 éléments dans le support."

    Q_0 = qubit_annihilation(support[0], num_qubit)
    Q_1 = qubit_annihilation(support[1], num_qubit)
    Q_2 = qubit_annihilation(support[2], num_qubit)
    Q_3 = qubit_annihilation(support[3], num_qubit)

    Qt_0 = Q_0.conjugate().transpose()
    Qt_1 = Q_1.conjugate().transpose()
    Qt_2 = Q_2.conjugate().transpose()
    Qt_3 = Q_3.conjugate().transpose()

    qe_03_21 = Qt_1 @ Qt_2 @ Q_0 @ Q_3 - Qt_0 @ Qt_3 @ Q_1 @ Q_2

    return qe_03_21.simplify()
