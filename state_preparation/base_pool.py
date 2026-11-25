import numpy as np
from abc import ABC, abstractmethod

from qiskit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp


class BasePool(ABC):

    @abstractmethod
    def get_commutators(self) -> list[SparsePauliOp]:
        raise NotImplementedError("Method hasn't been implemented yet")

    @abstractmethod
    def improve_ansatz(
        self, ansatz: QuantumCircuit, energie_gradients: np.ndarray
    ) -> tuple[QuantumCircuit, int]:
        raise NotImplementedError("Method hasn't been implemented yet")
