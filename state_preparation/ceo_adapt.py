import numpy as np
from scipy.optimize import minimize


from qiskit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp
from qiskit.primitives import StatevectorEstimator


from .pool import construct_pool, get_commutators
from .measures import mesure_commutators
from .ansatz import improve_ansatz
from .vqe_solver import minimize_expectation_value


def ground_state_with_CEO_ADAPT_VQE(
    hamiltonian: SparsePauliOp,
    num_electron: int,
    max_iter: int = 50,
    threshold: float = 1e-4,
) -> QuantumCircuit:
    """Prepare the circuit for generating the ground state of a given hamiltonian."""

    # 1. Construire le pool d'opérateurs -> Devrait seulement contenir des opérateurs de type d'excitation de qubit simple et double.
    pool = construct_pool(hamiltonian)
    commutators = get_commutators(hamiltonian, pool)

    # 2. Initialiser l'ansatz, avec l'état initial HF -> À faire
    num_qubits = hamiltonian.num_qubits
    ansatz = QuantumCircuit(num_qubits)
    # Préparer HF necessite le num d'electrons
    ansatz.x(range(0, num_electron))

    # 3 Main Loop:
    parameters = []
    energie = np.inf
    for iter in range(max_iter):

        # 3.1 Mesurer les commutateurs
        energie_gradients = mesure_commutators(ansatz, parameters, commutators)

        # 3.2 Arrêter si on est dessou du threshold
        if np.linalg.norm(energie_gradients) < threshold:
            return ansatz, parameters, energie

        # 3.3 Trouver ce qu'on ajoute dans l'ansatz et ajouter un paramètre
        ansatz = improve_ansatz(ansatz, energie_gradients, pool, iter)
        parameters.append(0)

        # 3.4 Faire une VQE afin d'optimiser les paramètres et d'obtenir l'énergie moyenne.
        estimator = StatevectorEstimator()

        results = minimize_expectation_value(
            hamiltonian, ansatz, parameters, estimator, minimize
        )
        energie = results.fun
        parameters = results.x.tolist()

    return "Could not converge"
