from abc import ABC, abstractmethod

import numpy as np

from qiskit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp


class BaseOperatorPool(ABC):
    """A simple class for building pools of operators used in ADAPT-VQEs."""

    def __init__(self, hamiltonian: SparsePauliOp):
        """Basic constructor"""
        super().__init__()

    @abstractmethod
    def mesure_commutators(
        self, ansatz: QuantumCircuit, params: np.ndarray
    ) -> np.ndarray:
        """Mesure the commutators of all operators in the pool with the hamiltonian."""
        raise NotImplementedError(
            "This method needs to be implemented in a child class."
        )

    @abstractmethod
    def improve_ansatz(
        self,
        ansatz: QuantumCircuit,
        parameters: np.ndarray,
        energie_gradients: np.ndarray,
    ):
        """How is the ansatz improved based on this OperatorPool?"""
        raise NotImplementedError(
            "This method needs to be implemented in a child class."
        )
