import warnings
from tqdm import tqdm

import numpy as np
from typing import Type
from scipy.optimize import minimize

from qiskit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp
from qiskit.primitives import BaseSamplerV2

from advanced_estimator import estimate_operators_expectation_values
from advanced_estimator.commutation.base_commutation import BaseCommutation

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

    def run(
        self,
        commutation_module: BaseCommutation,
        sampler: BaseSamplerV2,
        shots: int,
    ):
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
            estimate_operators_expectation_values(
                observables=[self.hamiltonian],
                state_circuit=ansatz,
                sampler=sampler,
                commutation_module=commutation_module,
                shots_budget=shots,
            )[0]
        )
        # 2. Boucle principale
        for _ in tqdm(range(self.max_iter)):

            # 2.1 Mesurer les gradients
            energie_gradients = self.measure_commutators(
                ansatz,
                parameters,
                self.pool.get_commutators(),
                sampler,
                commutation_module,
                shots,
            )

            # 2.2 Arrêter si on est sous le seuil
            if np.linalg.norm(energie_gradients) < self.threshold:
                return ansatz, parameters, energie

            # 2.3 Optimise l'ansatz, ajoute le nombre de paramètres nécéssaire.
            ansatz, nb_param_added = self.pool.improve_ansatz(ansatz, energie_gradients)
            parameters.extend([0.0] * nb_param_added)

            # 2.4 Réoptimiser tous les paramètres (VQE), en partant des valeurs trouvées précedaments.
            results = minimize_expectation_value(
                self.hamiltonian,
                ansatz,
                parameters,
                minimize,
                sampler,
                commutation_module,
                shots,
            )
            energie = float(results.fun)
            parameters = results.x.tolist()

        warnings.warn(
            f"ADAPT-VQE n'a pas convergé en {self.max_iter} itérations.", RuntimeWarning
        )
        return ansatz, parameters, energie

    def measure_commutators(
        self,
        ansatz: QuantumCircuit,
        params: list[float],
        commutators: list[SparsePauliOp],
        quantum_sampler: BaseSamplerV2,
        commutation_module: BaseCommutation,
        shots_budget: int,
    ) -> np.ndarray:
        """
        Simple fonction qui s'assure de ne pas avoir à mesurer des observables nuls.
        """
        non_nuls = [
            ix for ix, obs in enumerate(commutators) if not np.allclose(obs.coeffs, 0)
        ]

        gradients = np.zeros(len(commutators))
        if non_nuls:
            ansatz_parametrized = ansatz.assign_parameters(
                dict(zip(ansatz.parameters, params))
            )
            observables = [commutators[ix] for ix in non_nuls]
            estimation_values = estimate_operators_expectation_values(
                observables,
                ansatz_parametrized,
                quantum_sampler,
                commutation_module,
                shots_budget,
            )
            gradients[non_nuls] = estimation_values
        return gradients
