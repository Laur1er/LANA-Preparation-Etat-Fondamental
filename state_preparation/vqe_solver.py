from typing import Callable

from qiskit import QuantumCircuit
from qiskit.primitives import BaseSamplerV2
from qiskit.primitives import BaseEstimatorV2
from qiskit.quantum_info import SparsePauliOp
from scipy.optimize import OptimizeResult

from advanced_estimator.commutation.base_commutation import BaseCommutation
from advanced_estimator import estimate_operators_expectation_values


def minimize_expectation_value(
    observable: SparsePauliOp,
    ansatz: QuantumCircuit,
    starting_params: list,
    minimizer: Callable,
    sampler: BaseSamplerV2,
    commutation_module: BaseCommutation,
    shots_budget: int,
) -> OptimizeResult:
    """
    Uses the minimizer to search for the minimal expection value of the observable for the state that the ansatz can produce.

    Args:
        observable (SparsePauliOp): The observable which the expectation value will be minimized.
        ansatz (QuantumCircuit): A paramtrized quantum circuit used to produce quantum state.
        starting_params (list): The initial parameter of the circuit used to start the minimization.
        estimator (BaseEstimatorV2): A Qiskit EstimatorV2 to estimate the expectation value of the observable.
        minimizer (Callable): A callable function, based on scipy.optimize.minimize which only takes a function and starting params as inputs.

    Returns:
        OptimizeResult: The result of the optimization
    """

    def cost_function(params):

        ansatz_parametrized = ansatz.assign_parameters(
            dict(zip(ansatz.parameters, params))
        )
        cost = estimate_operators_expectation_values(
            [observable], ansatz_parametrized, sampler, commutation_module, shots_budget
        )[0]

        return cost

    result = minimizer(
        cost_function, starting_params, method="COBYLA", options={"maxiter": 1000}
    )

    return result
