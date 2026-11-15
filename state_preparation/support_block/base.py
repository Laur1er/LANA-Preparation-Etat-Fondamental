from abc import ABC, abstractmethod

import numpy as np

from qiskit.quantum_info import SparsePauliOp
from qiskit import QuantumCircuit


class BaseSupportOp(ABC):
    """
    Base class for all Building block needed for CEO-ADAPT's operator pool.
    """

    # Attributes
    support: tuple[int, ...]
    qes: list[SparsePauliOp]
    pool_start_ix: int

    # Constructor
    def __init__(self, support: tuple[int, ...], pool_start_ix: int):
        """
        Basic constructor for the SupportOps.
        """
        self.pool_start_ix = pool_start_ix
        self.support = support

    @abstractmethod
    def improve_ansatz(
        self, ansatz: QuantumCircuit, gradients: np.ndarray
    ) -> QuantumCircuit:
        """
        Improve current ansatz based on qes.
        """
        raise NotImplementedError("Method hasn't been implemented yet")

    @abstractmethod
    def get_gradients(self, gradients_qes: np.ndarray) -> float:
        """
        Gets the maximal gradient for this SupportOP.
        """
        raise NotImplementedError("Method hasn't been implemented yet")
