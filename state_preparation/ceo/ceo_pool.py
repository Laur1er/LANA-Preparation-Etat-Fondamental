import numpy as np
from itertools import product, combinations

from qiskit.quantum_info import SparsePauliOp
from qiskit import QuantumCircuit

# Importation Pool
from ..base_pool import BasePool

# Importation des Opérateurs du Pool
from .base_block import BaseSupportBlock
from .single import SingleExcitationSupportBlock
from .double_diff_spin import DoubleExcitationDifferentSpinSupportBlock
from .double_same_spin import DoubleExcitationSameSpinSupportBlock


class CEOPool(BasePool):
    """
    Pool de l'algorithme CEO-ADAPT-VQE.

    Les excitations de qubit sont regroupées par support dans des blocs
    (BaseSupportBlock). Chaque bloc a toujours 3 opérateurs, complétés par des
    opérateurs nuls au besoin, pour que les gradients se lisent par groupes de 3.

    Attributs:
        operators: les blocs du pool.
        commutators: les commutateurs [H, T] de chaque opérateur, 3 par bloc.
        num_qubits: le nombre de qubits.
    """

    # Attributs
    commutators: list[SparsePauliOp]
    operators: list[BaseSupportBlock]
    num_qubits: int

    def __init__(self, hamiltonian: SparsePauliOp):
        """
        Construit le pool et les commutateurs [H, T] pour l'hamiltonien donné.
        """
        self.operators = []
        self.commutators = []
        self._construct_pool(hamiltonian)

    def _construct_pool(self, hamiltonian: SparsePauliOp):
        """
        Construit les blocs du pool (BaseSupportBlock), qui regroupent les excitations
        de qubits agissant sur un même support, et leurs commutateurs avec l'hamiltonien.
        """
        self.num_qubits = hamiltonian.num_qubits

        up = range(0, self.num_qubits, 2)
        down = range(1, self.num_qubits, 2)

        null_operator = SparsePauliOp(["I" * self.num_qubits], [0j])

        # Opérateurs excitation simple pour spin-orbitales up
        for support in combinations(up, 2):

            # Creation du block operator
            block_op = SingleExcitationSupportBlock(support, self.num_qubits)
            self.operators.append(block_op)

            # Calcul du commutateur, seulement 1 seuls qes
            commutator = hamiltonian @ block_op.qes[0] - block_op.qes[0] @ hamiltonian
            self.commutators.append(commutator.simplify())
            self.commutators.append(null_operator)
            self.commutators.append(null_operator)

        # Opérateurs excitation pour spin-orbitales down
        for support in combinations(down, 2):

            # Creation du block operator
            block_op = SingleExcitationSupportBlock(support, self.num_qubits)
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
            block_op = DoubleExcitationDifferentSpinSupportBlock(
                support, self.num_qubits
            )
            self.operators.append(block_op)

            # Ajout des commutateurs, devrait en avoir 2.
            for eqs in block_op.qes:
                commutator = hamiltonian @ eqs - eqs @ hamiltonian
                self.commutators.append(commutator.simplify())
            self.commutators.append(null_operator)

        # Operateurs d'excitation double pour support de même spin up.
        for support in combinations(up, 4):
            block_op = DoubleExcitationSameSpinSupportBlock(support, self.num_qubits)
            self.operators.append(block_op)

            # Ajout des commutateurs, devrait en avoir 3.
            for eqs in block_op.qes:
                commutator = hamiltonian @ eqs - eqs @ hamiltonian
                self.commutators.append(commutator.simplify())

        # Operateurs d'excitation double pour support de même spin DOWN.
        for support in combinations(down, 4):
            block_op = DoubleExcitationSameSpinSupportBlock(support, self.num_qubits)
            self.operators.append(block_op)

            # Ajout des commutateurs, devrait en avoir 3.
            for eqs in block_op.qes:
                commutator = hamiltonian @ eqs - eqs @ hamiltonian
                self.commutators.append(commutator.simplify())

    def get_commutators(self) -> list[SparsePauliOp]:
        """Retourne les commutateurs [H, T], 3 par bloc, dans l'ordre de get_operators()."""
        return self.commutators

    def get_operators(self) -> list[SparsePauliOp]:
        """
        Retourne toutes les excitations du pool, 3 par bloc (nulles comprises).
        """
        generators: list[SparsePauliOp] = []
        for operators in self.operators:
            generators.extend(operators.qes)
        return generators

    def improve_ansatz(
        self,
        ansatz: QuantumCircuit,
        gradients: list[float],
        param_ix: int,
        generators: list[SparsePauliOp] | None = None,
    ) -> tuple[QuantumCircuit, int]:
        """
        Choisit le support dont les deux plus grands gradients, en valeur absolue,
        ont la plus grande somme (le meilleur OVP-CEO possible), puis laisse le bloc
        de ce support agrandir l'ansatz. Les gradients sont lus par groupes de 3,
        un groupe par bloc.

        Args:
            ansatz: circuit à agrandir.
            gradients: les gradients <[H, T]>, dans l'ordre de get_operators().
            param_ix: l'index du premier nouveau paramètre.
            generators: liste optionnelle; si elle est donnée, on y ajoute le
                générateur anti-hermitien de chaque nouveau paramètre, dans l'ordre
                des paramètres (pour le gradient exact de vqe_solver).

        Retour:
            L'ansatz modifié et le nombre de paramètres ajoutés.
        """
        gradients = np.asarray(gradients).reshape(-1, 3)
        abs_gradients = np.sort(np.abs(gradients), axis=1)
        gradients_support = abs_gradients[:, -1] + abs_gradients[:, -2]

        support_ix = int(np.argmax(gradients_support))
        operator = self.operators[support_ix]

        new_ansatz, nb_added = operator.improve_ansatz(
            ansatz,
            gradients[support_ix][: len(operator.qes)],
            param_ix,
            generators,
        )
        return new_ansatz, nb_added
