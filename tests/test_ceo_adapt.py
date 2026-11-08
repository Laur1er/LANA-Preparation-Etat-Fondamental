import pytest
import numpy as np

from qiskit.quantum_info import SparsePauliOp

from state_preparation.algorithm import ground_state_with_CEO_ADAPT_VQE


# Ici, on devrai mettre des hamiltoniens.
@pytest.mark.parametrize("hamiltonian", [SparsePauliOp])
def test_ceo_adapt_vqe(hamiltonian: SparsePauliOp):
    "Compare the ground state obtained with CEO-ADAPT-VQE with the real value using diagonalisation."

    # Calculer l'état fondamental avec la diagonalisation.
    eigenvalues, eigenvectors = np.linalg.eigh(hamiltonian.to_matrix())
    ground_state = eigenvectors[np.where(eigenvalues == np.min(eigenvalues))[0]]

    ansatz, param, ground_energie = ground_state_with_CEO_ADAPT_VQE(hamiltonian)
    ansatz.assi

    np.allclose()
