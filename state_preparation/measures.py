import numpy as np
from qiskit import QuantumCircuit
from qiskit.primitives import StatevectorEstimator
from qiskit.quantum_info import SparsePauliOp


def mesure_commutators(
    ansatz: QuantumCircuit, param: list[float], commutators: list[SparsePauliOp]
) -> np.ndarray:
    estimator = StatevectorEstimator()
    pub = (ansatz, commutators, param)
    job = estimator.run([pub])
    result = job.result()[0]

    return result.data.evs
