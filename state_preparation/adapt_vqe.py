import warnings

import numpy as np
from typing import Type
from scipy.optimize import minimize

from qiskit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp
from qiskit.primitives import BaseEstimatorV2

from .base_pool import BasePool
from .vqe_solver import minimize_expectation_value


class ADAPT_VQE:

    # Attributes
    hamiltonian: SparsePauliOp
    num_electron: int
    pool: BasePool
    output_dir: str
    max_iter: int
    threshold: float

    def __init__(
        self,
        hamiltonian: SparsePauliOp,
        num_electron: int,
        pool_class: Type[BasePool],
        output_dir: str | None = None,
        max_iter: int = 50,
        threshold: float = 1e-4,
    ):
        """
        Instancie le ADAPT-VQE à rouler.
        """
        self.hamiltonian = hamiltonian
        self.num_electron = num_electron
        self.output_dir = output_dir
        self.max_iter = max_iter
        self.threshold = threshold

        # Construction du pool
        self.pool = pool_class(hamiltonian)

    def run(self, quantum_estimator: BaseEstimatorV2):
        """
        Roule la boucle principale de l'algorithme ADAPT-VQE.
        La boucle devrait être la même peut importe la version.
        Le pool est responçable de l'amélioration de l'ansatz.
        """

        # 1. Initialiser l'ansatz avec l'état Hartree-Fock puis calculer son énergie.
        num_qubits = self.hamiltonian.num_qubits
        ansatz = QuantumCircuit(num_qubits)
        ansatz.x(range(0, self.num_electron))

        parameters: list[float] = []
        energie = float(
            quantum_estimator.run([(ansatz, self.hamiltonian)]).result()[0].data.evs
        )

        # 2. Boucle principale
        for _ in range(self.max_iter):

            # 2.1 Mesurer les gradients
            energie_gradients = self.mesure_commutators(
                quantum_estimator, ansatz, parameters, self.pool.get_commutators()
            )

            # 2.2 Arrêter si on est sous le seuil
            if np.linalg.norm(energie_gradients) < self.threshold:
                return ansatz, parameters, energie

            # 2.3 Optimise l'ansatz, ajoute le nombre de paramètres nécéssaire.
            ansatz, nb_param_added = self.pool.improve_ansatz(ansatz, energie_gradients)
            parameters.extend([0.0] * nb_param_added)

            # 2.4 Réoptimiser tous les paramètres (VQE), en partant des valeurs trouvées précedaments.
            results = minimize_expectation_value(
                self.hamiltonian, ansatz, parameters, quantum_estimator, minimize
            )
            energie = float(results.fun)
            parameters = results.x.tolist()

        warnings.warn(
            f"ADAPT-VQE n'a pas convergé en {self.max_iter} itérations.", RuntimeWarning
        )
        return ansatz, parameters, energie

    def mesure_commutators(
        self,
        quantum_estimator: BaseEstimatorV2,
        ansatz: QuantumCircuit,
        param: list[float],
        commutators: list[SparsePauliOp],
    ) -> np.ndarray:
        """
        Simple fonction qui s'assure de ne pas avoir à mesurer des observables nuls.
        """
        # Trouver les observables nuls (qui commutent avec le hamiltonien)
        non_nuls = [
            ix for ix, obs in enumerate(commutators) if not np.allclose(obs.coeffs, 0)
        ]

        gradients = np.zeros(len(commutators))
        if non_nuls:
            quantum_estimator
            pub = (ansatz, [commutators[i] for i in non_nuls], param)
            gradients[non_nuls] = quantum_estimator.run([pub]).result()[0].data.evs
        return gradients
