import numpy as np
from itertools import product, combinations

from qiskit.quantum_info import SparsePauliOp
from qiskit import QuantumCircuit

# Importation internes
from .support_block import (
    BaseSupportOp,
    SingleSupportOp,
    DoubleSameSpinSupportOp,
    DoubleDifferentSpinSupportOp,
)


class CEOPool:
    """Pool object for the CEO-ADAPT-VQE protocol."""

    # Attributs
    commutators: list[SparsePauliOp]
    operators: list[BaseSupportOp]
    nb_params: int

    def __init__(self, hamiltonian: SparsePauliOp):
        """
        Build the list of BaseSupportOp
        """
        self.nb_params = 0
        self.operators = []
        self.commutators = []
        self._construct_pool(hamiltonian)

    def _construct_pool(self, hamiltonian: SparsePauliOp):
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
    ) -> QuantumCircuit:
        gradients = np.asarray(gradients).reshape(-1, 3)

        # Ici, je devrais seulement trouver la sommes des deux plus grands gradients.
        gradients_support = np.sum(np.abs(gradients), axis=1) - np.min(
            np.abs(gradients), axis=1
        )

        support_ix = int(np.argmax(gradients_support))

        # Ici, on pourrait appliquer tetris.
        new_ansatz = self.operators[support_ix].improve_ansatz(
            ansatz, gradients[support_ix], self.nb_params
        )
        self.nb_params += 1
        return new_ansatz
