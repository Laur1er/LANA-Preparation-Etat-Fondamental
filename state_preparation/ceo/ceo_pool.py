import numpy as np
from itertools import product, combinations

from qiskit.quantum_info import SparsePauliOp
from qiskit import QuantumCircuit

# Importation Pool
from ..base_pool import BasePool

# Importation des Opérateurs du Pool
from .base_block import BaseSupportOp
from .single import SingleSupportOp
from .double_diff_spin import DoubleDifferentSpinSupportOp
from .double_same_spin import DoubleSameSpinSupportOp


class CEOPool(BasePool):
    """L'objet pool de l'algorithme CEO-ADAPT-VQE."""

    # Attributs
    commutators: list[SparsePauliOp]
    operators: list[BaseSupportOp]
    nb_params: int

    def __init__(self, hamiltonian: SparsePauliOp):
        """
        Instanciation de l'objet Pool nécéssaire au CEO-ADAPT-VQE.
        """
        self.nb_params = 0
        self.operators = []
        self.commutators = []
        self._construct_pool(hamiltonian)

    def _construct_pool(self, hamiltonian: SparsePauliOp):
        """
        Construction du pool d'opérateurs consitué de BaseSupportOp, les opérateurs d'excitations
        de qubits agissant sur le même support.
        """
        num_qubit = hamiltonian.num_qubits

        up = range(0, num_qubit, 2)
        down = range(1, num_qubit, 2)

        null_operator = SparsePauliOp(["I" * num_qubit], [0j])

        # Opérateurs excitation pour spin-orbitales up
        for support in combinations(up, 2):

            # Creation du block operator
            block_op = SingleSupportOp(support, num_qubit)
            self.operators.append(block_op)

            # Calcul du commutateur, seulement 1 seuls qes
            commutator = hamiltonian @ block_op.qes[0] - block_op.qes[0] @ hamiltonian
            self.commutators.append(commutator.simplify())
            self.commutators.append(null_operator)
            self.commutators.append(null_operator)

        # Opérateurs excitation pour spin-orbitales down
        for support in combinations(down, 2):

            # Creation du block operator
            block_op = SingleSupportOp(support, num_qubit)
            self.operators.append(block_op)

            # Calcul du commutateur, seulement 1 seul qes
            commutator = hamiltonian @ block_op.qes[0] - block_op.qes[0] @ hamiltonian
            self.commutators.append(commutator.simplify())
            self.commutators.append(null_operator)
            self.commutators.append(null_operator)

        # Operateurs d'excitation double pour support de deux spins. (|a1, b1, a2, b2>)
        supports = [
            (a1, b1, a2, b2)
            for (a1, a2), (b1, b2) in product(
                combinations(up, 2), combinations(down, 2)
            )
        ]
        for support in supports:
            block_op = DoubleDifferentSpinSupportOp(support, num_qubit)
            self.operators.append(block_op)

            # Ajout des commutateurs, devrait en avoir 2.
            for eqs in block_op.qes:
                commutator = hamiltonian @ eqs - eqs @ hamiltonian
                self.commutators.append(commutator.simplify())
            self.commutators.append(null_operator)

        # Operateurs d'excitation double pour support de même spin up.
        for support in combinations(up, 4):
            block_op = DoubleSameSpinSupportOp(support, num_qubit)
            self.operators.append(block_op)

            # Ajout des commutateurs, devrait en avoir 3.
            for eqs in block_op.qes:
                commutator = hamiltonian @ eqs - eqs @ hamiltonian
                self.commutators.append(commutator.simplify())

        # Operateurs d'excitation double pour support de même spin DOWN.
        for support in combinations(down, 4):
            block_op = DoubleSameSpinSupportOp(support, num_qubit)
            self.operators.append(block_op)

            # Ajout des commutateurs, devrait en avoir 3.
            for eqs in block_op.qes:
                commutator = hamiltonian @ eqs - eqs @ hamiltonian
                self.commutators.append(commutator.simplify())

    def get_commutators(self):
        return self.commutators

    def improve_ansatz(
        self, ansatz: QuantumCircuit, gradients: list[float]
    ) -> tuple[QuantumCircuit, int]:
        """
        On choisit le support avec l'OVP-CEO qui a le plus grand gradient.
        Comme gradients est la liste des valeurs moyennes de QE, on doit retrouver
        quels QE appartient à quel BaseSupportOp.

        Comme commutators contient 3 opérateurs par BaseSupportOp, mais que certain n'ont
        pas 3 QE sur leur support alors on y a attribué des opérateurs nuls, alors on doit
        trouver les deux QE avec le plus grand gradient afin d'avoir

        Returns:
            L'ansatz modifié et le nombre de paramètres ajoutés.
        """
        gradients = np.asarray(gradients).reshape(-1, 3)
        abs_gradients = np.sort(np.abs(gradients), axis=1)
        gradients_support = abs_gradients[:, -1] + abs_gradients[:, -2]

        support_ix = int(np.argmax(gradients_support))
        operator = self.operators[support_ix]

        new_ansatz, nb_added = operator.improve_ansatz(
            ansatz, gradients[support_ix][: len(operator.qes)], self.nb_params
        )
        self.nb_params += nb_added
        return new_ansatz, nb_added
