from abc import ABC, abstractmethod

import numpy as np

from qiskit.quantum_info import SparsePauliOp
from qiskit import QuantumCircuit


class BaseSupportBlock(ABC):
    """
    Les BaseSupportBlocks regroupent tous les opérateurs agissant sur un même
    support (sous-ensemble de spin-orbitales). Ils sont au cœur de CEO-ADAPT-VQE,
    puisque c'est le bloc qui construit les portes ajoutées à l'ansatz.

    Attributs:

        support -> Sous-ensemble d'indice des qubits représentant les spin-orbitales.

        qes -> Liste des opérateurs d'excitation de qubit possible sur le support.
    """

    support: tuple[int, ...]
    qes: list[SparsePauliOp]
    num_qubits: int

    def __init__(self, support: tuple[int, ...], num_qubits: int):
        """
        Initialise le bloc avec son support et 3 opérateurs nuls, que les
        classes filles remplacent par leurs excitations.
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
        generators: list[SparsePauliOp] | None = None,
    ) -> tuple[QuantumCircuit, int]:
        """
        Améliore l'ansatz selon les règles de CEO-ADAPT-VQE grâce aux
        opérateurs d'excitation de qubits couplés.

        Args:
            ansatz: circuit auquel on doit ajouter une amélioration.
            gradients: les gradients associés aux différentes qes. L'ordre est maintenue.
            param_ix: l'index du premier nouveau paramètre.
            generators: liste optionnelle; si elle est donnée, on y ajoute le
                générateur anti-hermitien de chaque nouveau paramètre, dans l'ordre
                des paramètres (pour le gradient exact de vqe_solver).

        Retour:
            L'ansatz et le nombre de paramètres ajoutés.
        """
        raise NotImplementedError("Method hasn't been implemented yet")
