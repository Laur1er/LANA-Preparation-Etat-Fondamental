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
                    "IZIZ",
                    "IIZZ",
                    "YXXY",
                    "XXYY",
                    "YYXX",
                    "XYYX",
                    "ZIIZ",
                    "ZIZI",
                    "IZZI",
                    "ZZII",
                ],
                coeffs=[
                    -2.64458666 + 0.0j,
                    -1.08189696 + 0.0j,
                    -1.08189696 + 0.0j,
                    -0.69850039 + 0.0j,
                    -0.69850039 + 0.0j,
                    -0.12062523 + 0.0j,
                    -0.16868898 + 0.0j,
                    -0.04530262 + 0.0j,
                    0.04530262 + 0.0j,
                    0.04530262 + 0.0j,
                    -0.04530262 + 0.0j,
                    -0.16592785 + 0.0j,
                    -0.12062523 + 0.0j,
                    -0.16592785 + 0.0j,
                    -0.17441288 + 0.0j,
                ],
            ),
            2,
        )
    ],
)
def test_with_h2(hamiltonian: tuple[SparsePauliOp, int]):
    "Compare the ground energie obtained with CEO-ADAPT-VQE with the real value using diagonalisation."

    # On ne cherche pas l'état fondamental du Hamiltonien, mais l'état fondamental avec num_electrons.
    hamiltonian, num_electrons = hamiltonian
    idx = [
        i
        for i in range(2**hamiltonian.num_qubits)
        if bin(i).count("1") == num_electrons
    ]
    e_exact = np.linalg.eigvalsh(hamiltonian.to_matrix()[np.ix_(idx, idx)])[0]
    _, _, energie = ground_state_with_CEO_ADAPT_VQE(hamiltonian, num_electrons)

    assert np.allclose(e_exact, energie)
