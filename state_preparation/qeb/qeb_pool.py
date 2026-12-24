import numpy as np
from itertools import product, combinations

from qiskit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp

# Importation Pool
from ..base_pool import BasePool
from ..operators.qubit_excitation import (
    single_qubit_excitation_operator,
    double_qubit_excitation_operator,
)
from ..utils import make_parameter
from .qeb_gates import single_qubit_excitation_circuit, double_qubit_excitation_circuit


class QEBPool(BasePool):
    """
    Pool de l'algorithme QEB-ADAPT-VQE : chaque opérateur est une excitation
    de qubit (simple ou double), ajoutée à l'ansatz avec son circuit minimal
    en CNOT (2 pour une simple, 13 pour une double).

    Attributs:
        num_qubits: le nombre de qubits.
        operators: les excitations de qubit T (anti-hermitiennes) du pool.
        supports: supports[i] est le support de operators[i]; sa longueur
            (2 ou 4) dit si c'est une excitation simple ou double.
    """

    operators: list[SparsePauliOp]
    supports: list[tuple[int, ...]]
    num_qubits: int

    def __init__(self, hamiltonian: SparsePauliOp):
        """
        Construit le pool pour le nombre de qubits de l'hamiltonien.
        """
        self.num_qubits = hamiltonian.num_qubits
        self.operators = []
        self.supports = []
        self._construct_pool()

    def _add(self, support: tuple[int, ...]):
        """Ajoute au pool l'excitation de qubit simple ou double sur le support."""
        if len(support) == 2:
            operator = single_qubit_excitation_operator(support, self.num_qubits)
        else:
            operator = double_qubit_excitation_operator(support, self.num_qubits)
        self.operators.append(operator)
        self.supports.append(tuple(support))

    def _construct_pool(self):
        """
        Construction du pool d'opérateurs consitué d'excitation de qubits.
        """
        up = range(0, self.num_qubits, 2)
        down = range(1, self.num_qubits, 2)

        # Opérateurs excitation simple pour spin-orbitales up
        for support in combinations(up, 2):
            self._add(support)

        # Opérateurs excitation pour spin-orbitales down
        for support in combinations(down, 2):
            self._add(support)

        # Operateurs d'excitation double pour support de deux spins. (|a1, b1, a2, b2>)
        for (a1, a2), (b1, b2) in product(combinations(up, 2), combinations(down, 2)):
            self._add((a1, b1, a2, b2))
            self._add((a1, b2, a2, b1))

        # Operateurs d'excitation double pour support de même spin (up, puis down).
        for spin in (up, down):
            for a, b, c, d in combinations(spin, 4):
                self._add((a, b, c, d))
                self._add((a, c, b, d))
                self._add((a, d, c, b))

    def get_operators(self) -> list[SparsePauliOp]:
        """Retourne les excitations de qubit du pool, dans le même ordre que les gradients."""
        return self.operators

    def improve_ansatz(
        self,
        ansatz: QuantumCircuit,
        energy_gradients: np.ndarray,
        param_ix: int,
        generators: list[SparsePauliOp] | None = None,
    ) -> tuple[QuantumCircuit, int]:
        """
        Ajoute exp(θ T) pour l'excitation T dont le gradient est le plus grand
        en valeur absolue, avec son circuit minimal en CNOT.

        Args:
            ansatz: circuit auquel on ajoute l'excitation.
            energy_gradients: les gradients <[H, T]>, dans l'ordre de get_operators().
            param_ix: l'index du nouveau paramètre.
            generators: liste optionnelle; si elle est donnée, on y ajoute le
                générateur anti-hermitien de chaque nouveau paramètre, dans l'ordre
                des paramètres (pour le gradient exact de vqe_solver).

        Retour:
            L'ansatz et le nombre de paramètres ajoutés (1).
        """
        operator_ix = int(np.argmax(np.abs(energy_gradients)))
        support = self.supports[operator_ix]
        if generators is not None:
            generators.append(self.operators[operator_ix])
        theta = make_parameter(param_ix)

        if len(support) == 2:
            gate = single_qubit_excitation_circuit(support, theta, self.num_qubits)
        else:
            gate = double_qubit_excitation_circuit(support, theta, self.num_qubits)

        ansatz.compose(gate, inplace=True)
        return ansatz, 1
