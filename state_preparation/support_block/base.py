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

    # Constructor
    def __init__(self, support: tuple[int, ...]):
        """
        Basic constructor for the SupportOps.
        """
        self.support = support

    @abstractmethod
    def improve_ansatz(
        self, ansatz: QuantumCircuit, gradients: list[float], param_ix: int
    ) -> QuantumCircuit:
        """
        Improve current ansatz based on qes.
        """
        raise NotImplementedError("Method hasn't been implemented yet")
