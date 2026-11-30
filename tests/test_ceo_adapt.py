import pytest
import numpy as np

from qiskit.quantum_info import SparsePauliOp

from state_preparation import ADAPT_VQE
from state_preparation.ceo import CEOPool
from state_preparation.exact_sampler import ExactSampler
from advanced_estimator.commutation import GeneralCommutation


# Ici, on devrai mettre des hamiltoniens.
@pytest.mark.parametrize(
    ["hamiltonian", "num_electrons"],
    [
        [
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
        ]
    ],
)
def test_with_h2(hamiltonian: SparsePauliOp, num_electrons: int):
    "Compare the ground energie obtained with CEO-ADAPT-VQE with the real value using diagonalisation."

    # Sampler exact (sans bruit de shots) pour un test déterministe.
    sampler = ExactSampler()

    # On ne cherche pas l'état fondamental du Hamiltonien, mais l'état fondamental avec le bon nombre d'électrons.
    ix = [
        i
        for i in range(2**hamiltonian.num_qubits)
        if bin(i).count("1") == num_electrons
    ]
    e_exact = np.linalg.eigvalsh(hamiltonian.to_matrix()[np.ix_(ix, ix)])[0]

    # Maintenant utilise l'algo.
    adapt = ADAPT_VQE(hamiltonian, num_electrons, CEOPool)
    _, _, energie = adapt.run(GeneralCommutation(), sampler, 3500)

    assert np.allclose(e_exact, energie)
