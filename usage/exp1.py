import matplotlib.pyplot as plt

from qiskit.quantum_info import SparsePauliOp
from qiskit.primitives import StatevectorEstimator

from state_preparation import ADAPT_VQE
from state_preparation.ceo import CEOPool

# Ici, on devrai mettre des hamiltoniens.
hamiltonian = SparsePauliOp(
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
)


# Maintenant utilise l'algo.
quantum_estimator = StatevectorEstimator()
adapt = ADAPT_VQE(hamiltonian, 2, CEOPool)
ansatz, params, energie = adapt.run(quantum_estimator)

ansatz.draw("mpl")
plt.show()
