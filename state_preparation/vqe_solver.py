from typing import Callable

from qiskit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp
from scipy.optimize import OptimizeResult

from .estimator_claude import ExactSimulator


def minimize_expectation_value(
    simulator: ExactSimulator,
    ansatz: QuantumCircuit,
    starting_params: list,
    minimizer: Callable,
    generators: list[SparsePauliOp] | None = None,
    initial_state: QuantumCircuit | None = None,
) -> OptimizeResult:
    """
    Cherche avec le minimiseur l'énergie minimale des états que l'ansatz peut produire.

    Args:
        simulator (ExactSimulator): simulateur exact qui contient l'hamiltonien.
        ansatz (QuantumCircuit): circuit paramétré qui prépare l'état quantique.
        starting_params (list): paramètres initiaux du circuit, point de départ de la minimisation.
        minimizer (Callable): fonction de minimisation avec la signature de
            scipy.optimize.minimize (fonction, paramètres initiaux, method=...).
        generators (list[SparsePauliOp] | None): les générateurs A_k de l'ansatz, un par
            paramètre, dans l'ordre des paramètres. Si donnés (avec initial_state), BFGS
            reçoit le gradient exact (méthode adjointe de ExactSimulator.energy_and_gradient)
            au lieu de l'estimer par différences finies, ce qui est beaucoup plus rapide.
        initial_state (QuantumCircuit | None): circuit sans paramètres qui prépare l'état
            de départ (Hartree-Fock), requis avec generators.

    Retour:
        OptimizeResult: le résultat de l'optimisation (BFGS).
    """

    if generators is not None:
        if initial_state is None:
            raise ValueError("initial_state est requis avec generators.")
        if len(generators) != len(starting_params):
            raise ValueError(
                "Il faut un générateur par paramètre. "
                f"Reçu: {len(generators)} générateurs, {len(starting_params)} paramètres."
            )

        def energy_and_gradient(params):
            return simulator.energy_and_gradient(params, generators, initial_state)

        # gtol par défaut (1e-5) : BFGS ne bouge pas si le gradient du nouveau
        # paramètre est plus petit, et ADAPT ne peut plus descendre sous ce seuil.
        return minimizer(
            energy_and_gradient,
            starting_params,
            method="BFGS",
            jac=True,
            options={"gtol": 1e-8},
        )

    def cost_function(params):

        ansatz_parametrized = ansatz.assign_parameters(
            dict(zip(ansatz.parameters, params))
        )
        return simulator.energy(ansatz_parametrized)

    result = minimizer(cost_function, starting_params, method="BFGS")

    return result
