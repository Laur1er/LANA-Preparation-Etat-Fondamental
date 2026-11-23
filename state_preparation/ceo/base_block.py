from abc import ABC, abstractmethod

import numpy as np

from qiskit.quantum_info import SparsePauliOp
from qiskit import QuantumCircuit


class BaseSupportBlock(ABC):
    """
    Les BaseSupportBlocks sont des objets qui centralisent tous les opérateurs agissant sur
    un seul support (sous-ensemble de spin-orbitales). Ils sont nécessaire pour l'algorithme
    CEO-ADAPT-VQE puisqu'il jouent un rôle central dans la construction de l'ansatz.

    Attributs:

        support -> Sous-ensemble d'indice des qubits représentant les spin-orbitales.

        qes -> Liste des opérateurs d'excitation de qubit possible sur le support.
    """

    support: tuple[int, ...]
    qes: list[SparsePauliOp]
    num_qubits: int

    def __init__(self, support: tuple[int, ...], num_qubits: int):
        """
        Constructeur basique, le support est l'élément central de l'objet.
        """
        self.support = support
        self.num_qubits = num_qubits
        self.qes = [
            SparsePauliOp(["I" * num_qubits], [0]),
            SparsePauliOp(["I" * num_qubits], [0]),
            SparsePauliOp(["I" * num_qubits], [0]),
        ]

    @abstractmethod
    def improve_ansatz(
        self,
        ansatz: QuantumCircuit,
        gradients: list[float],
        param_ix: int,
    ) -> tuple[QuantumCircuit, int]:
        """
        Améliore l'ansatz selon les règles de CEO-ADAPT-VQE grâce aux
        opérateurs d'excitation de qubits couplés.

        Args:
            ansatz: circuit auquel on doit ajouter une amélioration.
            gradients: les gradients associés aux différentes qes. L'ordre est maintenue.
            param_ix: l'index du premier nouveau paramètre.

        Retour:
            L'ansatz et le nombre de paramètres ajoutés.
        """
        raise NotImplementedError("Method hasn't been implemented yet")
