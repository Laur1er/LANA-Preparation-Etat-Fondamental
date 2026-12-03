import pytest

import numpy as np

from state_preparation.operators.qubit_annihilation import qubit_annihilation


def test_qubit_annihilation_operators():
    """Vérifie que l'opérateur d'annihilation de qubit est |0><1|."""
    annihilation = qubit_annihilation(0, 1)
    assert np.allclose(annihilation.to_matrix(), np.array([[0, 1], [0, 0]]))


def test_qubit_creation_operator():
    """Vérifie que l'opérateur de création de qubit (l'adjoint) est |1><0|."""
    creation = qubit_annihilation(0, 1).conjugate().transpose()
    assert np.allclose(creation.to_matrix(), np.array([[0, 0], [1, 0]]))
