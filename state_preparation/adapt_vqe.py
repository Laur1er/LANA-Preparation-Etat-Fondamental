import warnings
from dataclasses import dataclass, field
from tqdm import tqdm
from typing import Type

import numpy as np
from scipy.optimize import minimize

from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import SparsePauliOp

from .base_pool import BasePool
from .estimator_claude import ExactSimulator
from .vqe_solver import minimize_expectation_value

# Base de portes utilisée pour compter les CNOT, les portes et la profondeur.
BASIS_GATES = ["cx", "u"]


@dataclass
class ResultsADAPT:
    """
    Résultats d'une exécution de ADAPT-VQE.

    Attributs:
        energy: Énergie électronique finale (valeur moyenne de l'hamiltonien).
        converged: True si la norme des gradients est passée sous le seuil
            avant d'atteindre max_iter.
        threshold: Seuil de convergence sur la norme des gradients.
        num_iteration: Nombre d'itérations ADAPT effectuées (une par ajout au circuit).
        num_params: Nombre de paramètres variationnels de l'ansatz final.
        num_paulis_to_mes: Nombre de chaînes de Pauli distinctes (hors identité)
            à mesurer pour une évaluation des gradients, soit l'union des chaînes
            des commutateurs [H, G] de tout le pool.
        circuit_depth: Profondeur du circuit transpilé dans la base BASIS_GATES.
        n_gates: Nombre total de portes du circuit transpilé.
        n_cnot: Nombre de CNOT du circuit transpilé.
        quantum_circuit: Ansatz final, encore paramétré.
        parameters: Valeurs optimales des paramètres, dans l'ordre de
            quantum_circuit.parameters.
        energy_history: Énergie après chaque itération; l'élément 0 est
            l'énergie Hartree-Fock.
    """

    energy: float
    converged: bool
    threshold: float
    num_iteration: int
    num_params: int
    num_paulis_to_mes: int
    circuit_depth: int
    n_gates: int
    n_cnot: int
    quantum_circuit: QuantumCircuit
    parameters: list[float] = field(default_factory=list)
    energy_history: list[float] = field(default_factory=list)

    def bound_circuit(self) -> QuantumCircuit:
        """Retourne l'ansatz avec les paramètres optimaux assignés."""
        return self.quantum_circuit.assign_parameters(
            dict(zip(self.quantum_circuit.parameters, self.parameters))
        )


class ADAPT_VQE:
    """
    Algorithme ADAPT-VQE générique.

    La boucle est la même pour toutes les variantes : c'est le pool
    (CEO, QEB, ...) qui décide comment l'ansatz grandit à chaque itération.
    """

    hamiltonian: SparsePauliOp
    num_electron: int
    pool: BasePool
    max_iter: int
    threshold: float

    def __init__(
        self,
        hamiltonian: SparsePauliOp,
        num_electron: int,
        pool_class: Type[BasePool],
        max_iter: int = 50,
        threshold: float = 1e-3,
    ):
        """
        Prépare un ADAPT-VQE à rouler.

        Args:
            hamiltonian: Hamiltonien qubit de la molécule.
            num_electron: Nombre d'électrons; les num_electron premiers qubits
                sont occupés dans l'état Hartree-Fock.
            pool_class: Classe du pool d'opérateurs (ex. CEOPool, QEBPool),
                instanciée avec l'hamiltonien.
            max_iter: Nombre maximal d'itérations ADAPT.
            threshold: Seuil sur la norme des gradients pour déclarer la convergence.
        """
        self.hamiltonian = hamiltonian
        self.num_electron = num_electron
        self.max_iter = max_iter
        self.threshold = threshold
        self.pool = pool_class(hamiltonian)

    def _hartree_fock_circuit(self) -> QuantumCircuit:
        """Circuit qui prépare l'état Hartree-Fock |0...01...1>."""
        circuit = QuantumCircuit(self.hamiltonian.num_qubits)
        circuit.x(range(self.num_electron))
        return circuit

    def _num_paulis_to_measure(self, generators: list[SparsePauliOp]) -> int:
        """
        Nombre de chaînes de Pauli distinctes à mesurer pour une
        évaluation des gradients : l'union des chaînes des commutateurs [H, G]
        de tout le pool. Une chaîne commune à plusieurs commutateurs n'est
        mesurée qu'une fois. Les opérateurs nuls ne coûtent rien.
        """
        identity = "I" * self.hamiltonian.num_qubits
        paulis: set[str] = set()
        for generator in generators:
            if np.allclose(generator.coeffs, 0):
                continue
            commutator = (
                self.hamiltonian @ generator - generator @ self.hamiltonian
            ).simplify()
            paulis.update(commutator.paulis.to_labels())
        paulis.discard(identity)
        return len(paulis)

    def run(self) -> ResultsADAPT:
        """
        Roule la boucle principale de ADAPT-VQE.

        À chaque itération :
            1. mesurer les gradients <[H, G]> de tous les opérateurs du pool;
            2. arrêter si leur norme est sous le seuil;
            3. laisser le pool agrandir l'ansatz;
            4. réoptimiser tous les paramètres (VQE) en partant des valeurs précédentes.

        Retour:
            Un ResultsADAPT décrivant l'ansatz final et son coût.
        """
        simulator = ExactSimulator(self.hamiltonian)
        generators = self.pool.get_operators()

        hartree_fock = self._hartree_fock_circuit()
        ansatz = hartree_fock.copy()
        parameters: list[float] = []

        # Générateur de chaque paramètre de l'ansatz, pour le gradient exact du VQE.
        ansatz_generators: list[SparsePauliOp] = []
        energy = float(simulator.energy(ansatz))
        energy_history = [energy]

        converged = False
        num_iter = 0

        for _ in tqdm(range(self.max_iter), f"Boucle ADAPT"):
            bound_ansatz = ansatz.assign_parameters(
                dict(zip(ansatz.parameters, parameters))
            )
            gradients = simulator.commutator_expectations(bound_ansatz, generators)

            if np.linalg.norm(gradients) < self.threshold:
                converged = True
                break

            ansatz, num_added = self.pool.improve_ansatz(
                ansatz, gradients, len(parameters), ansatz_generators
            )
            parameters.extend([0.0] * num_added)

            optimization = minimize_expectation_value(
                simulator,
                ansatz,
                parameters,
                minimize,
                generators=ansatz_generators,
                initial_state=hartree_fock,
            )
            energy = float(optimization.fun)
            parameters = optimization.x.tolist()

            energy_history.append(energy)
            num_iter += 1

        if not converged:
            warnings.warn(
                f"ADAPT-VQE n'a pas convergé en {self.max_iter} itérations.",
                RuntimeWarning,
            )

        # On transpile le circuit avec ses paramètres optimaux assignés : avec des
        # paramètres libres, les angles des portes MVP deviennent des expressions
        # symboliques qui grossissent à chaque porte, et transpile devient très lent.
        bound_ansatz = ansatz.assign_parameters(
            dict(zip(ansatz.parameters, parameters))
        )
        transpiled = transpile(
            bound_ansatz, basis_gates=BASIS_GATES, optimization_level=1
        )

        return ResultsADAPT(
            energy=energy,
            converged=converged,
            threshold=self.threshold,
            num_iteration=num_iter,
            num_params=len(parameters),
            num_paulis_to_mes=self._num_paulis_to_measure(generators),
            circuit_depth=transpiled.depth(),
            n_gates=transpiled.size(),
            n_cnot=transpiled.count_ops().get("cx", 0),
            quantum_circuit=ansatz,
            parameters=parameters,
            energy_history=energy_history,
        )
