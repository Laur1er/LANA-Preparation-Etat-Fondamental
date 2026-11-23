from qiskit.quantum_info import SparsePauliOp
from qiskit.circuit import QuantumCircuit

from .base_block import BaseSupportOp
from .ceo_gates import ovp_ceo_gate, mvp_ceo_gate
from ..operators.qubit_annihilation import qubit_annihilation


class DoubleDifferentSpinSupportOp(BaseSupportOp):
    """
    Support block operator for double excitation qubit operators on different spin-orbitals type.

    Support : (a1, b1, a2, b2), avec a = spin up et b = spin down.
        qes[0] = T1 : a1 b1 -> a2 b2
        qes[1] = T2 : a1 b2 -> a2 b1
    """

    def __init__(self, support: tuple[int, ...], num_qubit: int):
        """
        Constructor for the DoubleDifferentSpinSupportOp.
        """
        super().__init__(support)
        self.qes = self._build_qes(support, num_qubit)

    def _build_qes(
        self, support: tuple[int, ...], num_qubit: int
    ) -> list[SparsePauliOp]:
        """
        Contructs the 2 spin-conserving double qubit excitation operators of the support.
        """
        assert len(support) == 4

        Q_0 = qubit_annihilation(support[0], num_qubit)
        Q_1 = qubit_annihilation(support[1], num_qubit)
        Q_2 = qubit_annihilation(support[2], num_qubit)
        Q_3 = qubit_annihilation(support[3], num_qubit)

        Qt_0 = Q_0.conjugate().transpose()
        Qt_1 = Q_1.conjugate().transpose()
        Qt_2 = Q_2.conjugate().transpose()
        Qt_3 = Q_3.conjugate().transpose()

        qe_01_23 = Qt_2 @ Qt_3 @ Q_0 @ Q_1 - Qt_0 @ Qt_1 @ Q_2 @ Q_3
        qe_03_12 = Qt_1 @ Qt_2 @ Q_0 @ Q_3 - Qt_0 @ Qt_3 @ Q_1 @ Q_2
        return [qe_01_23.simplify(), qe_03_12.simplify()]

    def improve_ansatz(
        self,
        ansatz: QuantumCircuit,
        gradients: list[float],
        param_ix: int,
        eps: float = 1e-8,
    ) -> tuple[QuantumCircuit, int]:
        """
        Ajoute l'opérateur DVG-CEO de ce support à l'ansatz.

        - 2 gradients non nuls -> MVP : exp(θ1 T1 + θ2 T2), 2 paramètres, 13 CNOT
        - 1 gradient non nul   -> OVP : exp(θ (T1 ± T2)),  1 paramètre,  9 CNOT

        Retourne l'ansatz modifié et le nombre de paramètres ajoutés,
        pour que l'appelant fasse avancer param_ix d'autant.
        """
        nonzero = [abs(g) > eps for g in gradients[: len(self.qes)]]

        if all(nonzero):
            gate, params = mvp_ceo_gate(param_ix)
        elif any(nonzero):
            # Sur l'état courant, l'OVP agit comme la seule QE à gradient non nul ;
            # le signe ne change donc pas le gradient. On prend celui de g1*g2 par cohérence.
            sign = 1 if gradients[0] * gradients[1] >= 0 else -1
            gate, theta = ovp_ceo_gate(param_ix, sign=sign)
            params = (theta,)
        else:
            raise ValueError(
                f"Support {self.support} : tous les gradients sont nuls, rien à ajouter."
            )

        ansatz.append(gate, list(self.support))
        return ansatz, len(params)
