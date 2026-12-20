"""
Simulateur exact (sans shots) basé sur le vecteur d'état et des matrices creuses.

Le Hamiltonien est converti une seule fois en matrice creuse. Les valeurs moyennes sont
calculées directement sur le vecteur d'état : aucune transpilation, aucun regroupement en
cliques et aucun développement des commutateurs en chaînes de Pauli.
"""

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import expm_multiply

from qiskit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp, Statevector


class ExactSimulator:
    """
    Simulateur exact pour ADAPT-VQE.

    Attributs:

        hamiltonian -> Le Hamiltonien de qubits.

        h_matrix -> Le Hamiltonien sous forme de matrice creuse (CSR).
    """

    hamiltonian: SparsePauliOp
    h_matrix: csr_matrix

    def __init__(self, hamiltonian: SparsePauliOp):
        """
        Convertit le Hamiltonien en matrice creuse une seule fois.
        """
        self.hamiltonian = hamiltonian
        self.h_matrix = hamiltonian.to_matrix(sparse=True).tocsr()
        self._cache: dict[int, tuple[SparsePauliOp, csr_matrix | None]] = {}

    # ------------------------------------------------------------------ #
    # Outils internes
    # ------------------------------------------------------------------ #
    def _matrix(self, operator: SparsePauliOp) -> csr_matrix | None:
        """
        Retourne la matrice creuse de l'opérateur (None si l'opérateur est nul).
        Le cache est indexé par l'identité de l'objet, qui est conservé pour rester valide.
        """
        key = id(operator)
        if key not in self._cache:
            if np.allclose(operator.coeffs, 0):
                matrix = None
            else:
                matrix = operator.to_matrix(sparse=True).tocsr()
            self._cache[key] = (operator, matrix)
        return self._cache[key][1]

    @staticmethod
    def _state(circuit: QuantumCircuit | NDArray[np.complex128]) -> NDArray[np.complex128]:
        """
        Retourne le vecteur d'état d'un circuit sans paramètres libres (ou le vecteur lui-même).
        """
        if isinstance(circuit, QuantumCircuit):
            if circuit.num_parameters > 0:
                raise ValueError(
                    "Le circuit contient des paramètres libres, il faut les assigner avant."
                )
            circuit = circuit.remove_final_measurements(inplace=False)
            # Statevector simule une PauliEvolutionGate avec sa matrice dense (2^n x 2^n),
            # ce qui est très lent. On la décompose d'abord en rotations de Pauli.
            if any(
                instruction.operation.name == "PauliEvolution"
                for instruction in circuit.data
            ):
                circuit = circuit.decompose(gates_to_decompose=["PauliEvolution"])
            return Statevector(circuit).data
        return np.asarray(circuit, dtype=np.complex128)

    # ------------------------------------------------------------------ #
    # Valeurs moyennes à partir d'un circuit
    # ------------------------------------------------------------------ #
    def energy(self, circuit: QuantumCircuit) -> float:
        """
        Calcule <ψ|H|ψ> pour l'état produit par le circuit (sans paramètres libres).
        """
        psi = self._state(circuit)
        return float(np.vdot(psi, self.h_matrix @ psi).real)

    def commutator_expectations(
        self, circuit: QuantumCircuit, generators: list[SparsePauliOp]
    ) -> NDArray[np.float64]:
        """
        Calcule <ψ|[H, G]|ψ> = 2 Re<Hψ|Gψ> pour chaque générateur anti-hermitien G.
        C'est équivalent à mesurer les commutateurs H @ G - G @ H du pool, sans les développer.
        Les opérateurs nuls donnent 0.

        Args:
            circuit: circuit sans paramètres libres qui prépare |ψ>.
            generators: les opérateurs anti-hermitiens G (ex. les qes des blocs du pool).

        Retour:
            Les valeurs moyennes des commutateurs, dans le même ordre que generators.
        """
        psi = self._state(circuit)
        h_psi = self.h_matrix @ psi

        values = np.zeros(len(generators))
        for ix, generator in enumerate(generators):
            matrix = self._matrix(generator)
            if matrix is not None:
                values[ix] = 2 * np.vdot(h_psi, matrix @ psi).real
        return values

    # ------------------------------------------------------------------ #
    # Ansatz défini par ses générateurs (optionnel, pour BFGS)
    # ------------------------------------------------------------------ #
    def energy_and_gradient(
        self,
        params: list[float] | NDArray[np.float64],
        generators: list[SparsePauliOp],
        initial_state: QuantumCircuit | NDArray[np.complex128],
    ) -> tuple[float, NDArray[np.float64]]:
        """
        Calcule l'énergie et son gradient exact pour l'ansatz

            |ψ(θ)> = exp(θ_n A_n) ... exp(θ_1 A_1) |ψ0>

        où A_k = generators[k] est anti-hermitien (un générateur par paramètre).
        Le gradient est obtenu par la méthode adjointe :

            dE/dθ_k = 2 Re<λ_k| A_k |ψ_k>,

        avec |ψ_k> = exp(θ_k A_k) ... exp(θ_1 A_1)|ψ0> et <λ_k| = <ψ| H exp(θ_n A_n) ... exp(θ_{k+1} A_{k+1}).

        Args:
            params: les paramètres θ.
            generators: les générateurs A_k, dans l'ordre d'application.
            initial_state: circuit sans paramètres (ex. Hartree-Fock) ou vecteur d'état |ψ0>.

        Retour:
            L'énergie et le gradient (même longueur que params). Compatible avec
            scipy.optimize.minimize(..., jac=True).
        """
        params = np.asarray(params, dtype=float)
        assert len(params) == len(generators), "Il faut un générateur par paramètre."

        matrices = [self._matrix(generator) for generator in generators]

        # Passe avant: |ψ> = Π exp(θ_k A_k) |ψ0>
        psi = self._state(initial_state).copy()
        for theta, matrix in zip(params, matrices):
            if matrix is not None:
                psi = expm_multiply(theta * matrix, psi)

        lam = self.h_matrix @ psi
        energy = float(np.vdot(psi, lam).real)

        # Passe arrière: on défait chaque porte sur |ψ> et sur |λ>.
        gradient = np.zeros(len(params))
        for k in range(len(params) - 1, -1, -1):
            matrix = matrices[k]
            if matrix is None:
                continue
            gradient[k] = 2 * np.vdot(lam, matrix @ psi).real
            psi = expm_multiply(-params[k] * matrix, psi)
            lam = expm_multiply(-params[k] * matrix, lam)

        return energy, gradient
