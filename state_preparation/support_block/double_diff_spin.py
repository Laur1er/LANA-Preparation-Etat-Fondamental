import numpy as np

from qiskit.quantum_info import SparsePauliOp
from qiskit.circuit import Parameter, QuantumCircuit
from qiskit.circuit.library import PauliEvolutionGate

from .base import BaseSupportOp
from ..qubit_excitation import qubit_annihilation


class DoubleDifferentSpinSupportOp(BaseSupportOp):
    """
    Support block operator for double excitation qubit operators on different spin-orbitals type.
    """

    def __init__(self, support: tuple[int, ...], num_qubit: int):
        """
        Constructor for the DoubleDifferentSpinSupportOp.
        """
        super().__init__(support)
        self.qes = self._build_qes(support, num_qubit)

    def _build_qes(self, support: set, num_qubit: int) -> list[SparsePauliOp]:
        """
        Contructs the 3 double qubit excitation operators for a support of same sign spin-orbitals.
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
        self, ansatz: QuantumCircuit, gradients: list[float], param_ix: int
    ):

        if (gradients[0] < 0 and gradients[1] < 0) or (
            gradients[0] > 0 and gradients[1] > 0
        ):
            generator = self.qes[0] + self.qes[1]

        elif (gradients[0] < 0 and gradients[1] > 0) or (
            gradients[1] < 0 and gradients[0] > 0
        ):
            generator = self.qes[0] - self.qes[1]

        else:
            generator = self.qes[int(np.argmax(np.abs(gradients)))]

        theta = Parameter(f"θ{param_ix}")
        gate = PauliEvolutionGate((1j * generator).simplify(), time=theta)
        ansatz.compose(gate, inplace=True)

        return ansatz
