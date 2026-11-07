import numpy as np

from qiskit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp

from state_preparation.algorithm import build_operator_pool


def ground_state_with_CEO_ADAPT_VQE(
    hamiltonian: SparsePauliOp,
    num_electrons: int,
    max_iter: int,
    threshold: float = 1e-3,
) -> QuantumCircuit:
    """Prepare the circuit for generating the ground state of a given hamiltonian."""

    # 1. Construire le pool d'opérateurs -> Devrait seulement contenir des opérateurs de type d'excitation de qubit simple et double.
    pool = build_operator_pool(hamiltonian)
    excitation_op, commutators, type, support = pool

    # 2. Initialiser l'ansatz, avec l'état initial HF -> À faire
    num_qubits = hamiltonian.num_qubits
    ansatz = QuantumCircuit(num_qubits)
    # Préparer HF necessite le num d'electrons

    # 3 Main Loop:
    parameters = []
    energie: float
    for iter in range(max_iter):

        # 3.1 Mesurer les commutateurs
        energie_gradients = mesure_commutators(ansatz, parameters, commutators)

        # 3.2 Arrêter si on est dessou du threshold
        if sum(energie_gradients) < threshold:
            return ansatz, parameters, energie

        # 3.3 Trouver ce qu'on ajoute dans l'ansatz et ajouter un paramètre
        ansatz, parameters = improve_ansatz(ansatz, parameters, energie_gradients, pool)

        # 3.4 Faire une VQE afin d'optimiser les paramètres et d'obtenir l'énergie moyenne.
        energie, parameters = optimize_with_VQE(
            hamiltonian, ansatz, parameters, estimator, minimiser
        )

    return "Could not converge"
