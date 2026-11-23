import numpy as np
from abc import ABC, abstractmethod

from qiskit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp


class BasePool(ABC):
    pass

    def get_commutators(self) -> list[SparsePauliOp]:
        pass

    def improve_ansatz(
        self, ansatz: QuantumCircuit, energie_gradients: np.ndarray
    ) -> tuple[QuantumCircuit, int]:
        pass
