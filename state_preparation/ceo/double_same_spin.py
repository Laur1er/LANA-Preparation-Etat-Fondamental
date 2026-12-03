import numpy as np

from qiskit.quantum_info import SparsePauliOp
from qiskit.circuit import QuantumCircuit

from .base_block import BaseSupportBlock
from ..operators.qubit_excitation import double_qubit_excitation_operator
from .ceo_gates import ovp_ceo_circuit, mvp_ceo_circuit
from ..utils import make_parameter


class DoubleExcitationSameSpinSupportBlock(BaseSupportBlock):
    """
    Les DoubleExcitationSameSpinSupportBlock contiennent les excitations de qubit
    agissant sur un support de 4 spin-orbitales de même spin. Les trois excitations
    doubles possibles sur le support (a, b, c, d) sont :

        T_{ab->cd}
        T_{ac->bd}
        T_{ad->bc}

    Attributs:

        support -> Les quatre indices des qubits (spin-orbitales de même spin).

        qes -> Liste des 3 opérateurs.

    """

    def __init__(self, support: tuple[int, ...], num_qubits: int):
        """
        Construit le bloc pour le support (a, b, c, d).
        """
        assert (
            len(support) == 4
        ), "Nécessite 4 éléments dans le support pour un DoubleExcitationSameSpinSupportBlock."

        super().__init__(support, num_qubits)
        self.qes = self._build_qes(support)

    def _build_qes(self, support: tuple[int, ...]) -> list[SparsePauliOp]:
        """
        Construit les trois opérateurs d'excitation qui conservent le spin total.
        """

        qe_01_23 = double_qubit_excitation_operator(support, self.num_qubits)

        other_support = [support[0], support[3], support[2], support[1]]
        qe_03_21 = double_qubit_excitation_operator(other_support, self.num_qubits)

        other_support = [support[0], support[2], support[1], support[3]]
        qe_02_13 = double_qubit_excitation_operator(other_support, self.num_qubits)

        return [qe_01_23, qe_02_13, qe_03_21]

    def improve_ansatz(
        self,
        ansatz: QuantumCircuit,
        gradients: list[float],
        param_ix: int,
        generators: list[SparsePauliOp] | None = None,
    ) -> tuple[QuantumCircuit, int]:
        """
        Ajoute un CEO à l'ansatz selon les gradients des 3 QEs du support:

            - Un seul QE avec un gradient non-nul: OVP-CEO (1 paramètre, 9 CNOTs).
            - Plusieurs QEs avec un gradient non-nul: MVP-CEO avec un paramètre
              par QE non-nul (2 ou 3 paramètres, 13 CNOTs).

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
        s = self.support

        source_orbs = [[s[0], s[1]], [s[0], s[2]], [s[0], s[3]]]
        target_orbs = [[s[2], s[3]], [s[1], s[3]], [s[1], s[2]]]

        active = [i for i, g in enumerate(gradients) if not np.isclose(g, 0.0)]

        if len(active) <= 1:
            i = active[0] if active else 0
            j = (i + 1) % 3
            params = [make_parameter(param_ix)]
            circuit = ovp_ceo_circuit(
                [source_orbs[i], source_orbs[j]],
                [target_orbs[i], target_orbs[j]],
                params[0],
                self.num_qubits,
                "sum",
            )
            if generators is not None:
                generators.append((self.qes[i] + self.qes[j]).simplify())
        else:
            params = [make_parameter(param_ix + k) for k in range(len(active))]
            circuit = mvp_ceo_circuit(
                [source_orbs[i] for i in active],
                [target_orbs[i] for i in active],
                params,
                self.num_qubits,
            )
            if generators is not None:
                generators.extend(self.qes[i] for i in active)

        ansatz.compose(circuit, inplace=True)
        return ansatz, len(params)
