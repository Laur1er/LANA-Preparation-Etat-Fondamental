import pytest
import numpy as np

from state_preparation import (
    simple_qubit_excitation_operator,
    double_qubit_excitation_operator,
)


@pytest.mark.parametrize(
    ["support", "num_qubits"], [[(0, 1), 2], [(3, 4), 6], [(4, 5), 7], [(0, 1), 4]]
)
def test_single_qe_op(support, num_qubits):
    """Un test dont je suis assez fier. Je compare les qe avec leur représentation en somme
    de projecteurs. Je sais que j'aurai pu utiliser les chaînes de Paulis, mais c'est beaucoup plus
    hot comme ça."""
    exp = np.zeros((2**num_qubits, 2**num_qubits), dtype=np.complex128)

    bina = np.array(
        [list(np.binary_repr(ix, num_qubits)) for ix in range(2**num_qubits)]
    )
    ix_init_state = np.where(
        np.logical_and(
            bina[:, num_qubits - 1 - support[0]] == "1",
            bina[:, num_qubits - 1 - support[1]] == "0",
        )
    )[0]
    ix_final_state = np.where(
        np.logical_and(
            bina[:, num_qubits - 1 - support[0]] == "0",
            bina[:, num_qubits - 1 - support[1]] == "1",
        )
    )[0]

    exp[ix_init_state, ix_final_state] -= 1
    exp[ix_final_state, ix_init_state] += 1

    qe = simple_qubit_excitation_operator(support, num_qubits)
    assert np.all(qe.to_matrix() == exp)


@pytest.mark.parametrize(
    ["support", "num_qubits"],
    [[(0, 1, 2, 3), 4], [(1, 2, 3, 4), 6], [(4, 5, 0, 1), 7], [(4, 0, 3, 1), 5]],
)
def test_double_qe_op(support, num_qubits):
    """Encore un test dont je suis assez fier. Je compare les qe avec leur représentation en somme
    de projecteurs. Je sais que j'aurai pu utiliser les chaînes de Paulis, mais c'est beaucoup plus
    hot comme ça."""
    exp = np.zeros((2**num_qubits, 2**num_qubits), dtype=np.complex128)

    states = np.array(
        [list(np.binary_repr(ix, num_qubits)) for ix in range(2**num_qubits)]
    )
    ix_init_state = np.where(
        np.logical_and.reduce(
            (
                states[:, num_qubits - 1 - support[0]] == "1",
                states[:, num_qubits - 1 - support[1]] == "1",
                states[:, num_qubits - 1 - support[2]] == "0",
                states[:, num_qubits - 1 - support[3]] == "0",
            )
        )
    )[0]
    ix_final_state = np.where(
        np.logical_and.reduce(
            (
                states[:, num_qubits - 1 - support[0]] == "0",
                states[:, num_qubits - 1 - support[1]] == "0",
                states[:, num_qubits - 1 - support[2]] == "1",
                states[:, num_qubits - 1 - support[3]] == "1",
            )
        )
    )[0]

    exp[ix_init_state, ix_final_state] -= 1
    exp[ix_final_state, ix_init_state] += 1

    qe = double_qubit_excitation_operator(support, num_qubits)
    assert np.all(qe.to_matrix() == exp)
