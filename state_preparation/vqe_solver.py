from typing import Callable

from qiskit import QuantumCircuit
from scipy.optimize import OptimizeResult

from .estimator_claude import ExactSimulator


def minimize_expectation_value(
    simulator: ExactSimulator,
    ansatz: QuantumCircuit,
    starting_params: list,
    minimizer: Callable,
) -> OptimizeResult:
    """
    Cherche avec le minimiseur l'énergie minimale des états que l'ansatz peut produire.

    Args:
        simulator (ExactSimulator): simulateur exact qui contient l'hamiltonien.
        ansatz (QuantumCircuit): circuit paramétré qui prépare l'état quantique.
        starting_params (list): paramètres initiaux du circuit, point de départ de la minimisation.
        minimizer (Callable): fonction de minimisation avec la signature de
            scipy.optimize.minimize (fonction, paramètres initiaux, method=...).

    Retour:
        OptimizeResult: le résultat de l'optimisation (BFGS).
    """

    def cost_function(params):

        ansatz_parametrized = ansatz.assign_parameters(
            dict(zip(ansatz.parameters, params))
        )
        return simulator.energy(ansatz_parametrized)

    result = minimizer(cost_function, starting_params, method="BFGS")

    return result
