from qiskit.quantum_info import SparsePauliOp
from qiskit.circuit import QuantumCircuit

from .base_block import BaseSupportBlock
from ..operators.qubit_excitation import (
    double_qubit_excitation_operator_01_23,
    double_qubit_excitation_operator_03_21,
)


class DoubleExcitationDifferentSpinSupportBlock(BaseSupportBlock):
    """
    Les DoubleExcitationDifferentSpinSupportBlock sont des objets qui centralisent les opérateurs d'excitation
    de qubit agissant sur un support de 4 spin-orbitales avec 2 up et 2 down. Les 2 eqs charactéristique
    des excitation double sur ce support {a2,b2,a1,b1} sont:

        qes[0] = T1 : a1 b1 -> a2 b2
        qes[1] = T2 : a1 b2 -> a2 b1
    """

    def __init__(self, support: tuple[int, ...], num_qubit: int):
        """
        Constructeur pour le DoubleExcitationDifferentSpinSupportBlock.
        """
        assert (
            len(support) == 2
        ), "Nécessite 4 éléments dans le support pour un DoubleExcitationDifferentSpinSupportBlock."

        super().__init__(support)
        self.qes = self._build_qes(support, num_qubit)

    def _build_qes(
        self, support: tuple[int, ...], num_qubit: int
    ) -> list[SparsePauliOp]:
        """
        Construit les deux opérateurs d'excitation qui conservent le spin total.
        """
        qe_01_23 = double_qubit_excitation_operator_01_23(support, num_qubit)
        qe_03_12 = double_qubit_excitation_operator_03_21(support, num_qubit)

        return [qe_01_23, qe_03_12]

    def improve_ansatz(
        self,
        ansatz: QuantumCircuit,
        gradients: list[float],
        param_ix: int,
    ) -> tuple[QuantumCircuit, int]:
        """
        Retourne l'ansatz modifié et le nombre de paramètres ajoutés.
        """
        pass
