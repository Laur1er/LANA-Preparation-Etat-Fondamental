import pytest
import numpy as np

from qiskit.quantum_info import SparsePauliOp

from state_preparation.ceo_adapt import ground_state_with_CEO_ADAPT_VQE


# Ici, on devrai mettre des hamiltoniens.
@pytest.mark.parametrize(
    "hamiltonian",
    [
        (
            SparsePauliOp(
                [
                    "IIII",
                    "IIIZ",
                    "IIZI",
                    "IZII",
                    "ZIII",
                    "IIZZ",
                    "IZIZ",
                    "YYYY",
                    "XXYY",
                    "YYXX",
                    "XXXX",
                    "ZIIZ",
                    "IZZI",
                    "ZIZI",
                    "ZZII",
                ],
                coeffs=[
                    -0.33562923 + 0.0j,
                    -0.28220597 + 0.0j,
                    0.64828256 + 0.0j,
                    -0.28220597 + 0.0j,
                    0.64828256 + 0.0j,
                    0.14936431 + 0.0j,
                    0.1910155 + 0.0j,
                    0.03949318 + 0.0j,
                    0.03949318 + 0.0j,
                    0.03949318 + 0.0j,
                    0.03949318 + 0.0j,
                    0.18885749 + 0.0j,
                    0.18885749 + 0.0j,
                    0.20032334 + 0.0j,
                    0.14936431 + 0.0j,
                ],
            ),
            2,
        )
    ],
)
def test_with_h2(hamiltonian: tuple[SparsePauliOp, int]):
    "Compare the ground energie obtained with CEO-ADAPT-VQE with the real value using diagonalisation."

    hamiltonian, num_electrons = hamiltonian
    eigenvalues, _ = np.linalg.eigh(hamiltonian.to_matrix())
    _, _, energie = ground_state_with_CEO_ADAPT_VQE(hamiltonian, num_electrons)

    assert np.allclose(min(eigenvalues), energie)
