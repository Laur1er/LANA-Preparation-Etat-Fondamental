from typing import Callable

from qiskit import QuantumCircuit
from qiskit.primitives import BaseEstimatorV2
from qiskit.quantum_info import SparsePauliOp
from scipy.optimize import OptimizeResult


def minimize_expectation_value(
    observable: SparsePauliOp,
    ansatz: QuantumCircuit,
    starting_params: list,
    estimator: BaseEstimatorV2,
    minimizer: Callable,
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

        ansataz_parametrized = ansatz.assign_parameters(
            dict(zip(ansatz.parameters, params))
        )
        job = estimator.run([(ansataz_parametrized, observable)])
        cost = job.result()[0].data.evs

        return cost

    result = minimizer(
        cost_function, starting_params, method="COBYLA", options={"maxiter": 1000}
    )

    return result
