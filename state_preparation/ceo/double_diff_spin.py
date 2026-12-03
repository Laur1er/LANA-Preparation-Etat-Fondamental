import numpy as np

from qiskit.quantum_info import SparsePauliOp
from qiskit.circuit import QuantumCircuit

from .base_block import BaseSupportBlock
from ..utils import make_parameter
from ..operators.qubit_excitation import (
    double_qubit_excitation_operator,
)

from .ceo_gates import ovp_ceo_circuit, mvp_ceo_circuit


class DoubleExcitationDifferentSpinSupportBlock(BaseSupportBlock):
    """
    Les DoubleExcitationDifferentSpinSupportBlock contiennent les excitations de
    qubit agissant sur un support de 4 spin-orbitales, 2 up (a1, a2) et 2 down
    (b1, b2). Pour le support (a1, b1, a2, b2), les deux excitations doubles qui
    conservent le spin sont :

        qes[0] = T1 : a1 b1 -> a2 b2
        qes[1] = T2 : a1 b2 -> a2 b1
        qes[2] = 0
    """

    def __init__(self, support: tuple[int, ...], num_qubits: int):
        """
        Construit le bloc pour le support (a1, b1, a2, b2).
        """
        assert (
            len(support) == 4
        ), "Nécessite 4 éléments dans le support pour un DoubleExcitationDifferentSpinSupportBlock."

        super().__init__(support, num_qubits)
        self.qes = self._build_qes(support)

    def _build_qes(self, support: tuple[int, ...]) -> list[SparsePauliOp]:
        """
        Construit les deux excitations qui conservent le spin total. La liste a
        3 opérateurs (le dernier est nul) pour rester cohérente avec les autres blocs.
        """
        qe_01_23 = double_qubit_excitation_operator(support, self.num_qubits)

        support = [support[0], support[3], support[2], support[1]]
        qe_03_21 = double_qubit_excitation_operator(support, self.num_qubits)

        return [qe_01_23, qe_03_21, SparsePauliOp(["I" * self.num_qubits], [0j])]

    def improve_ansatz(
        self,
        ansatz: QuantumCircuit,
        gradients: list[float],
        param_ix: int,
        generators: list[SparsePauliOp] | None = None,
    ) -> tuple[QuantumCircuit, int]:
        """
        Ajoute un CEO à l'ansatz selon les gradients de T1 et T2 :

            - un seul gradient non nul : OVP-CEO exp(θ (T1 ± T2)) (1 paramètre, 9 CNOT);
            - sinon : MVP-CEO exp(θ1 T1 + θ2 T2) (2 paramètres, 13 CNOT).

        Args:
            ansatz: circuit à agrandir.
            gradients: les gradients des 3 opérateurs du bloc.
            param_ix: l'index du premier nouveau paramètre.
            generators: liste optionnelle; si elle est donnée, on y ajoute le
                générateur anti-hermitien de chaque nouveau paramètre, dans l'ordre
                des paramètres (pour le gradient exact de vqe_solver).

        Retour:
            L'ansatz modifié et le nombre de paramètres ajoutés.
        """
        source_orbs = [
            [self.support[0], self.support[1]],
            [self.support[0], self.support[3]],
        ]
        target_orbs = [
            [self.support[2], self.support[3]],
            [self.support[1], self.support[2]],
        ]
        t1, t2 = self.qes[0], self.qes[1]

        # Si un seul QE est non-nul, ajouter le OVP-CEO max.
        if np.count_nonzero(np.asarray(gradients)) == 1:
            param = make_parameter(param_ix)
            sign = (
                "diff" if gradients[0] * gradients[1] < 0 else "sum"
            )  # Sera toujours la somme, puisque 1 des deux est nécessairement nul.
            if generators is not None:
                generators.append((t1 - t2 if sign == "diff" else t1 + t2).simplify())
            ansatz.compose(
                ovp_ceo_circuit(source_orbs, target_orbs, param, self.num_qubits, sign),
                inplace=True,
            )
            return ansatz, 1

        # Sinon, on ajoute un MVP avec deux paramètres
        else:
            params = [make_parameter(param_ix), make_parameter(param_ix + 1)]
            # T1 et T2 commutent : exp(θ1 T1 + θ2 T2) = exp(θ1 T1) exp(θ2 T2).
            if generators is not None:
                generators.extend([t1, t2])
            ansatz.compose(
                mvp_ceo_circuit(source_orbs, target_orbs, params, self.num_qubits),
                inplace=True,
            )
            return ansatz, 2
