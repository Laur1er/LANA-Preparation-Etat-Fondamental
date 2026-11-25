from qiskit.quantum_info import SparsePauliOp
from qiskit.circuit import QuantumCircuit
from qiskit.circuit.library import PauliEvolutionGate


from .base_block import BaseSupportBlock
from ..operators.qubit_excitation import simple_qubit_excitation_operator
from ..utils import make_parameter


class SingleExcitationSupportBlock(BaseSupportBlock):
    """
        Les SingleExcitationSupportBlocks sont des objets qui centralisent l'opérateur d'excitation
        de qubit agissant sur un support de deux spin-orbitales de même type. Ces block ont aussi 3
        opérateurs afin de faciliter le repérage dans le pool, mais qes[1] et qes[2] contiennent des
        oprérateurs nuls tandis que qes[0] contient l'opérateur d'excitation simple T_{a->b}.

    Attributs:

        support -> Sous-ensemble de deux indices des qubits représentant les spin-orbitales de même type.

        qes -> Liste de 3 opérateurs:  [T_{a -> b}, 0, 0]

    """

    def __init__(self, support: tuple[int, ...], num_qubit: int):
        """
        Constructeur pour le SingleExcitationSupportBlock.
        """
        assert (
            len(support) == 2
        ), "Nécessite 2 éléments dans le support pour un SingleExcitationSupportBlock."

        super().__init__(support, num_qubit)
        self.qes[0] = simple_qubit_excitation_operator(support, num_qubit)

    def improve_ansatz(
        self, ansatz: QuantumCircuit, gradients: list[float], param_ix: int
    ) -> tuple[QuantumCircuit, int]:
        """
        Ajoute exp(θ T) à l'ansatz. Retourne l'ansatz et le nombre de paramètres ajoutés (1).
        """
        theta = make_parameter(param_ix)
        gate = PauliEvolutionGate((1j * self.qes[0]).simplify(), time=theta)
        ansatz.append(gate, list(self.support))
        return ansatz, 1
