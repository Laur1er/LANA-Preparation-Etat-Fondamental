from itertools import combinations

from qiskit.quantum_info import SparsePauliOp
from qiskit.circuit import QuantumCircuit
from qiskit.circuit.library import PauliEvolutionGate

from .base_block import BaseSupportBlock
from .ceo_gates import make_parameter, ovp_ceo_gate, mvp_ceo_gate
from ..operators.qubit_annihilation import qubit_annihilation
from ..operators.qubit_excitation import (
    double_qubit_excitation_operator_01_23,
    double_qubit_excitation_operator_02_13,
    double_qubit_excitation_operator_03_21,
)

# Pour chaque paire (i, j) de QEs du support, ordre local des qubits du support tel que
# qes[i] = T1 = T(l0 l1 -> l2 l3) et qes[j] = T2 = T(l0 l3 -> l1 l2),
# soit la convention des portes de ceo_gates.py. Ainsi, on réutilise les circuits efficaces.
#   qes[0] = T(01 -> 23), qes[1] = T(02 -> 13), qes[2] = T(03 -> 12)
_PAIR_ORDER = {
    (0, 2): (0, 1, 2, 3),  # T(01->23), T(03->12)
    (0, 1): (0, 1, 3, 2),  # T(01->32) = T(01->23), T(02->13)
    (1, 2): (0, 2, 1, 3),  # T(02->13), T(03->21) = T(03->12)
}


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

    def __init__(self, support: tuple[int, ...], num_qubit: int):
        """
        Constructeur pour les DoubleExcitationSameSpinSupportBlock.
        """
        assert (
            len(support) == 2
        ), "Nécessite 4 éléments dans le support pour un DoubleExcitationSameSpinSupportBlock."

        super().__init__(support)
        self.qes = self._build_qes(support, num_qubit)

    def _build_qes(
        self, support: tuple[int, ...], num_qubit: int
    ) -> list[SparsePauliOp]:
        """
        Contructs the 3 double qubit excitation operators for a support of same sign spin-orbitals.
        """

        qe_01_23 = double_qubit_excitation_operator_01_23(support, num_qubit)
        qe_02_13 = double_qubit_excitation_operator_02_13(support, num_qubit)
        qe_03_12 = double_qubit_excitation_operator_03_21(support, num_qubit)

        return [qe_01_23, qe_02_13, qe_03_12]

    def _local_qubits(self, pair: tuple[int, int]) -> list[int]:
        """Qubits du support dans l'ordre attendu par les portes OVP/MVP pour cette paire."""
        return [self.support[k] for k in _PAIR_ORDER[pair]]

    def improve_ansatz(
        self,
        ansatz: QuantumCircuit,
        gradients: list[float],
        param_ix: int,
        eps: float = 1e-8,
    ) -> tuple[QuantumCircuit, int]:
        """
        Ajoute l'opérateur DVG-CEO de ce support à l'ansatz.

        - 3 gradients non nuls -> MVP à 3 paramètres : MVP(T_0, T_2) puis exp(θ T_1)
        - 2 gradients non nuls -> MVP à 2 paramètres sur ces deux QEs (13 CNOT)
        - 1 gradient non nul   -> OVP : exp(θ (T_i + T_j)), 1 paramètre (9 CNOT)

        Les trois QEs d'un même support commutent (elles agissent sur des sous-espaces
        disjoints), donc le produit des exponentielles est exact.

        Retourne l'ansatz modifié et le nombre de paramètres ajoutés.
        """
        nonzero = [k for k, g in enumerate(gradients[: len(self.qes)]) if abs(g) > eps]

        if len(nonzero) == 3:
            pair = (0, 2)
            gate, _ = mvp_ceo_gate(param_ix)
            ansatz.append(gate, self._local_qubits(pair))

            theta = make_parameter(param_ix + 2)
            evo = PauliEvolutionGate((1j * self._local_qes[1]).simplify(), time=theta)
            ansatz.append(evo, list(self.support))
            return ansatz, 3

        if len(nonzero) == 2:
            pair = tuple(nonzero)
            gate, _ = mvp_ceo_gate(param_ix)
            ansatz.append(gate, self._local_qubits(pair))
            return ansatz, 2

        if len(nonzero) == 1:
            # Une seule QE à gradient non nul : l'OVP a le même gradient et coûte moins de CNOT.
            i = nonzero[0]
            pair = next(p for p in _PAIR_ORDER if i in p)
            gate, _ = ovp_ceo_gate(param_ix, sign=+1)
            ansatz.append(gate, self._local_qubits(pair))
            return ansatz, 1

        raise ValueError(
            f"Support {self.support} : tous les gradients sont nuls, rien à ajouter."
        )
