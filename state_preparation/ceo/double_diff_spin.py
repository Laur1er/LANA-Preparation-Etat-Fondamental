import numpy as np

from qiskit.quantum_info import SparsePauliOp
from qiskit.circuit import QuantumCircuit

from .base_block import BaseSupportBlock
from ..utils import make_parameter
from ..operators.qubit_excitation import (
    double_qubit_excitation_operator_01_23,
    double_qubit_excitation_operator_03_21,
)

from .ceo_gates import ovp_ceo_circuit, mvp_ceo_circuit


class DoubleExcitationDifferentSpinSupportBlock(BaseSupportBlock):
    """
    Les DoubleExcitationDifferentSpinSupportBlock sont des objets qui centralisent les opérateurs d'excitation
    de qubit agissant sur un support de 4 spin-orbitales avec 2 up et 2 down. Les 2 eqs charactéristique
    des excitation double sur ce support {a2,b2,a1,b1} sont:

        qes[0] = T1 : a1 b1 -> a2 b2
        qes[1] = T2 : a1 b2 -> a2 b1
    """

    def __init__(self, support: tuple[int, ...], num_qubits: int):
        """
        Constructeur pour le DoubleExcitationDifferentSpinSupportBlock.
        """
        assert (
            len(support) == 4
        ), "Nécessite 4 éléments dans le support pour un DoubleExcitationDifferentSpinSupportBlock."

        super().__init__(support, num_qubits)
        self.qes = self._build_qes(support, self.num_qubits)

    def _build_qes(self, support: tuple[int, ...]) -> list[SparsePauliOp]:
        """
        Construit les deux opérateurs d'excitation qui conservent le spin total.
        """
        qe_01_23 = double_qubit_excitation_operator_01_23(support, self.num_qubits)
        qe_03_12 = double_qubit_excitation_operator_03_21(support, self.num_qubits)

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
        source_orbs = [
            [self.support[0], self.support[1]],
            [self.support[0], self.support[3]],
        ]
        target_orbs = [
            [self.support[2], self.support[3]],
            [self.support[1], self.support[2]],
        ]

        # Si un seul QE est non-nul, ajouter le OVP-CEO max.
        if len(np.count_nonzero(np.asarray(gradients))) == 1:
            param = make_parameter(param_ix)
            sign = "diff" if gradients[0] * gradients[1] < 0 else "sum"
            ansatz.compose(
                ovp_ceo_circuit(source_orbs, target_orbs, param, self.num_qubits, sign),
                inplace=True,
            )
            return ansatz, 1

        # Sinon, on ajoute un MVP avec deux paramètres
        else:
            params = [make_parameter(param_ix), make_parameter(param_ix + 1)]
            ansatz.compose(
                mvp_ceo_circuit(source_orbs, target_orbs, params, self.num_qubits),
                inplace=True,
            )
            return ansatz, 2
