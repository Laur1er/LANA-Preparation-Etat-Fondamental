from qiskit.quantum_info import SparsePauliOp
from qiskit.circuit import Parameter, QuantumCircuit
from qiskit.circuit.library import PauliEvolutionGate


from .base import BaseSupportOp
from ..qubit_excitation import qubit_annihilation


class SingleSupportOp(BaseSupportOp):
    """
    Support block of operators for simple excitation qubits.
    """

    def __init__(self, support: tuple[int, ...], num_qubit: int):
        """
        Constructor for SingleSupportOp. Only one qubit excitation operator: T_{a->b}
        """
        super().__init__(support)
        self.qes = [self._simple_qubit_excitation_operator(support, num_qubit)]

    def _simple_qubit_excitation_operator(
        self, support: tuple[int, ...], num_qubit: int
    ) -> SparsePauliOp:
        """Build the simple qubit excitation operator."""
        assert len(support) == 2

        Q_0 = qubit_annihilation(support[0], num_qubit)
        Q_1 = qubit_annihilation(support[1], num_qubit)

        qe_0_1 = Q_1.conjugate().transpose() @ Q_0 - Q_0.conjugate().transpose() @ Q_1
        return qe_0_1.simplify()

    def improve_ansatz(
        self, ansatz: QuantumCircuit, gradients: list[float], param_ix: int
    ):
        theta = Parameter(f"θ{param_ix}")
        gate = PauliEvolutionGate((1j * self.qes[0]).simplify(), time=theta)
        ansatz.compose(gate, inplace=True)
        return ansatz
