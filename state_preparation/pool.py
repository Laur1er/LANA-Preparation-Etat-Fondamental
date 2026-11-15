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

    def __init__(self, hamiltonian: SparsePauliOp):
        """
        Build the list of BaseSupportOp
        """
        self.operators = []
        self.commutators = []
        self._construct_pool(hamiltonian)

    def _construct_pool(self, hamiltonian: SparsePauliOp):
        num_qubit = hamiltonian.num_qubits
        start_ix = 0

        up = range(0, num_qubit, 2)
        down = range(1, num_qubit, 2)

        # Opérateurs excitation pour spin-orbitales up
        for support in combinations(up, 2):

            # Creation du block operator
            block_op = SingleSupportOp(support, start_ix, num_qubit)
            self.operators.append(block_op)

            # Calcul du commutateur, seulement 1 seuls qes
            commutator = hamiltonian @ block_op.qes[0] - block_op.qes[0] @ hamiltonian
            self.commutators.append(commutator.simplify())

            # Mise à jour de l'index
            start_ix += 1

        # Opérateurs excitation pour spin-orbitales down
        for support in combinations(down, 2):

            # Creation du block operator
            block_op = SingleSupportOp(support, start_ix, num_qubit)
            self.operators.append(block_op)

            # Calcul du commutateur, seulement 1 seul qes
            commutator = hamiltonian @ block_op.qes[0] - block_op.qes[0] @ hamiltonian
            self.commutators.append(commutator.simplify())

            # Mise à jour de l'index
            start_ix += 1

        # Operateurs d'excitation double pour support de deux spins. (|a1, b1, a2, b2>)
        supports = [
            (a1, b1, a2, b2)
            for (a1, a2), (b1, b2) in product(
                combinations(up, 2), combinations(down, 2)
            )
        ]
        for support in supports:
            block_op = DoubleDifferentSpinSupportOp(support, start_ix, num_qubit)
            self.operators.append(block_op)

            # Ajout des commutateurs, devrait en avoir 2.
            for eqs in block_op.qes:
                commutator = hamiltonian @ eqs - eqs @ hamiltonian
                self.commutators.append(commutator.simplify())
                start_ix += 1

        # Operateurs d'excitation double pour support de même spin up.
        for support in combinations(up, 4):
            block_op = DoubleSameSpinSupportOp(support, start_ix, num_qubit)
            self.operators.append(block_op)

            # Ajout des commutateurs, devrait en avoir 3.
            for eqs in block_op.qes:
                commutator = hamiltonian @ eqs - eqs @ hamiltonian
                self.commutators.append(commutator.simplify())
                start_ix += 1

        # Operateurs d'excitation double pour support de même spin DOWN.
        for support in combinations(down, 4):
            block_op = DoubleSameSpinSupportOp(support, start_ix, num_qubit)
            self.operators.append(block_op)

            # Ajout des commutateurs, devrait en avoir 3.
            for eqs in block_op.qes:
                commutator = hamiltonian @ eqs - eqs @ hamiltonian
                self.commutators.append(commutator.simplify())
                start_ix += 1

    def get_commutators(self):
        return self.commutators

    def improve_ansatz(self, ansatz: QuantumCircuit, gradients: list[float]):
        pass
