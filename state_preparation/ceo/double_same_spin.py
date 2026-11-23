import numpy as np

from qiskit.quantum_info import SparsePauliOp
from qiskit.circuit import QuantumCircuit

from .base_block import BaseSupportBlock
from ..operators.qubit_excitation import (
    double_qubit_excitation_operator_01_23,
    double_qubit_excitation_operator_02_13,
    double_qubit_excitation_operator_03_21,
)
from .ceo_gates import ovp_ceo_circuit, mvp_ceo_circuit
from ..utils import make_parameter


class DoubleExcitationSameSpinSupportBlock(BaseSupportBlock):
    """
    Les DoubleExcitationSameSpinSupportBlock sont des objets qui centralisent les opérateurs d'excitation
    de qubit agissant sur un support de 4 spin-orbitales de même type. Les trois eqs charactéristique
    des excitation double sur un support de même type {a,b,c,d} sont:

        T_{ab->cd}
        T_{ac->bd}
        T_{ad->bc}

    Attributs:

        support -> Sous-ensemble de quatres indices des qubits représentant les spin-orbitales de même type.

        qes -> Liste des 3 opérateurs.

    """

    def __init__(self, support: tuple[int, ...], num_qubits: int):
        """
        Constructeur pour les DoubleExcitationSameSpinSupportBlock.
        """
        assert (
            len(support) == 4
        ), "Nécessite 4 éléments dans le support pour un DoubleExcitationSameSpinSupportBlock."

        super().__init__(support, num_qubits)
        self.qes = self._build_qes(support, self.num_qubits)

    def _build_qes(self, support: tuple[int, ...]) -> list[SparsePauliOp]:
        """
        Contructs the 3 double qubit excitation operators for a support of same sign spin-orbitals.
        """

        qe_01_23 = double_qubit_excitation_operator_01_23(support, self.num_qubits)
        qe_02_13 = double_qubit_excitation_operator_02_13(support, self.num_qubits)
        qe_03_12 = double_qubit_excitation_operator_03_21(support, self.num_qubits)

        return [qe_01_23, qe_02_13, qe_03_12]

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
            [self.support[0], self.support[2]],
        ]
        target_orbs = [
            [self.support[2], self.support[3]],
            [self.support[1], self.support[2]],
            [self.support[1], self.support[3]],
        ]

        # Si un seul QE est non-nul, ajouter le OVP-CEO max.
        if len(np.nonzero(np.asarray(gradients))) == 1:
            param = make_parameter(param_ix)

            sign = "diff" if gradients[0] * gradients[1] < 0 else "sum"
            ansatz.compose(
                ovp_ceo_circuit(source_orbs, target_orbs, param, self.num_qubits, sign),
                inplace=True,
            )
            return ansatz, 1

        # Sinon, on ajoute un MVP avec deux paramètres
        else:
            params = [
                make_parameter(param_ix),
                make_parameter(param_ix + 1),
                make_parameter(param_ix + 1),
            ]
            ansatz.compose(
                mvp_ceo_circuit(source_orbs, target_orbs, params, self.num_qubits),
                inplace=True,
            )
            return ansatz, 2
