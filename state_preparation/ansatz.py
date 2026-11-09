import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.quantum_info import SparsePauliOp
from qiskit.circuit.library import PauliEvolutionGate


def improve_ansatz(
    ansatz: QuantumCircuit,
    energie_gradients: list[float],
    pool: list[SparsePauliOp],
):
    """Pour l'instant, seulement les opérateurs d'excitations de qubit simple"""

    # Construction de l'opérateur
    operator = pool[np.where(energie_gradients == max(energie_gradients))[0]]

    # Construction de la porte devrait être fait comme dans le papier.
    theta = Parameter("θ")
    gate = PauliEvolutionGate((1j * operator).simplify(), time=theta)

    # Trouver le support NE MARCHE PT PAS
    support = np.where(np.logical_xor(operator.paulis.z, operator.paulis.x))[0]
    ansatz.compose(gate, support)

    return ansatz
