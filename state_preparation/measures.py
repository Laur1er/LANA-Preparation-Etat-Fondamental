import numpy as np
from qiskit import QuantumCircuit
from qiskit.primitives import StatevectorEstimator
from qiskit.quantum_info import SparsePauliOp


def mesure_commutators(
    ansatz: QuantumCircuit, param: list[float], commutators: list[SparsePauliOp]
) -> np.ndarray:
    commutators = [c.simplify() for c in commutators]
    non_nuls = [i for i, c in enumerate(commutators) if not np.allclose(c.coeffs, 0)]

    evs = np.zeros(len(commutators))
    if non_nuls:
        estimator = StatevectorEstimator()
        pub = (ansatz, [commutators[i] for i in non_nuls], param)
        evs[non_nuls] = estimator.run([pub]).result()[0].data.evs
    return evs
