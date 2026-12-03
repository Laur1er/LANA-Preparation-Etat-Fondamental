import numpy as np
from abc import ABC, abstractmethod

from qiskit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp


class BasePool(ABC):
    """
    Interface commune des pools d'opérateurs de ADAPT-VQE.

    Un pool fournit les générateurs dont on mesure les gradients et décide
    comment agrandir l'ansatz à partir de ces gradients.
    """

    @abstractmethod
    def get_operators(self) -> list[SparsePauliOp]:
        """
        Retourne les générateurs anti-hermitiens G du pool. Les gradients
        <[H, G]> passés à improve_ansatz suivent le même ordre.
        """
        raise NotImplementedError("Method hasn't been implemented yet")

    @abstractmethod
    def improve_ansatz(
        self,
        ansatz: QuantumCircuit,
        energie_gradients: np.ndarray,
        param_ix: int,
        generators: list[SparsePauliOp] | None = None,
    ) -> tuple[QuantumCircuit, int]:
        """
        Ajoute à l'ansatz la ou les portes choisies à partir des gradients.

        Args:
            ansatz: circuit à agrandir.
            energie_gradients: les gradients <[H, G]>, dans l'ordre de get_operators().
            param_ix: l'index du premier nouveau paramètre.
            generators: liste optionnelle; si elle est donnée, on y ajoute le
                générateur anti-hermitien de chaque nouveau paramètre, dans l'ordre
                des paramètres (pour le gradient exact de vqe_solver).

        Retour:
            L'ansatz modifié et le nombre de paramètres ajoutés.
        """
        raise NotImplementedError("Method hasn't been implemented yet")
