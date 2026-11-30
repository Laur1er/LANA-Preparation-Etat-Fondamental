import os
import numpy as np
import matplotlib.pyplot as plt

from qiskit_aer import AerSimulator
from state_preparation import ADAPT_VQE, CEOPool
from advanced_estimator.commutation import GeneralCommutation

from ..utils_hamiltonian.hamiltonian import build_qubit_hamiltonian
from ..utils_hamiltonian.mapping import annihilation_operators_with_jordan_wigner

data = []

NUM_ELECTRONS = 4

SAMPLER = AerSimulator()

# Retrouver tout les données.
directory = "data/lih"
for file in os.listdir(directory):
    filename = os.fsdecode(file)
    if filename.endswith(".npz"):
        path = os.path.join(directory, filename)
        data.append(np.load(path))

energy_hf = []
energy_ceo = []
distances = []
for exp in data:

    dist = exp["distance"]
    e_nuc = exp["nuclear_energy"]
    one_body = exp["one_body"]
    two_body = exp["two_body"]
    e_hf = exp["energy_hartree_fock"]

    # Construction du Hamiltonien de qubit
    num_states = one_body.shape[0]
    annihilation_ops = annihilation_operators_with_jordan_wigner(num_states)
    creation_ops = [annihilation_op.adjoint() for annihilation_op in annihilation_ops]
    hamiltonian = build_qubit_hamiltonian(
        one_body, two_body, annihilation_ops, creation_ops
    )

    # Résolution à l'aide de CEO
    ceo_adapt = ADAPT_VQE(hamiltonian, NUM_ELECTRONS, CEOPool)
    ansatz, parameters, energie = ceo_adapt.run(GeneralCommutation(), SAMPLER, 5000)

    energy_ceo.append(energie + e_nuc)
    distances.append(dist)
    energy_hf.append(e_hf)

plt.plot(
    energy_hf,
    distances,
    "g--",
    energy_ceo,
    distances,
)
plt.show()
