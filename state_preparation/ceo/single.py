from qiskit.quantum_info import SparsePauliOp
from qiskit.circuit import QuantumCircuit

from .base_block import BaseSupportBlock
from ..operators.qubit_excitation import single_qubit_excitation_operator
from ..qeb.qeb_gates import single_qubit_excitation_circuit
from ..utils import make_parameter


class SingleExcitationSupportBlock(BaseSupportBlock):
    """
    Les SingleExcitationSupportBlocks contiennent l'excitation de qubit simple
    agissant sur un support de deux spin-orbitales de même spin. Comme tous les
    blocs, ils ont 3 opérateurs pour faciliter le repérage dans le pool : qes[0]
    est l'excitation simple T_{a->b}, et qes[1] et qes[2] sont nuls.

    Attributs:

        support -> Sous-ensemble de deux indices des qubits représentant les spin-orbitales de même type.

        qes -> Liste de 3 opérateurs:  [T_{a -> b}, 0, 0]

    """

    def __init__(self, support: tuple[int, ...], num_qubits: int):
        """
        Construit le bloc pour le support (a, b) : qes[0] = T_{a->b}.
        """
        assert (
            len(support) == 2
        ), "Nécessite 2 éléments dans le support pour un SingleExcitationSupportBlock."

        super().__init__(support, num_qubits)
        self.qes[0] = single_qubit_excitation_operator(support, num_qubits)

    def improve_ansatz(
        self,
        ansatz: QuantumCircuit,
        gradients: list[float],
        param_ix: int,
        generators: list[SparsePauliOp] | None = None,
    ) -> tuple[QuantumCircuit, int]:
        """
        Ajoute exp(θ T) à l'ansatz avec le circuit minimal à 2 CNOT.
        Retourne l'ansatz et le nombre de paramètres ajoutés (1).
        Si generators est donnée, on y ajoute T.
        """
        if generators is not None:
            generators.append(self.qes[0])
        theta = make_parameter(param_ix)
        gate = single_qubit_excitation_circuit(
            tuple(self.support), theta, self.num_qubits
        )
        ansatz.compose(gate, inplace=True)
        return ansatz, 1
