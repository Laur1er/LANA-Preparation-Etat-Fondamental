import pytest

import numpy as np

from state_preparation.pool import qubit_annihilation_operator


def test_qubit_annihilation_operators():
    """Small test to see if the operator is well implemented."""
    annihilation = qubit_annihilation_operator(0, 1)
    assert np.allclose(annihilation.to_matrix(), np.array([[0, 1], [0, 0]]))


def test_qubit_creation_operator():
    """Small test to see if the operator is well implemented."""
    creation = qubit_annihilation_operator(0, 1).conjugate().transpose()
    assert np.allclose(creation.to_matrix(), np.array([[0, 0], [1, 0]]))
