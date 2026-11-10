import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.quantum_info import SparsePauliOp
from qiskit.circuit.library import PauliEvolutionGate


def improve_ansatz(
    ansatz: QuantumCircuit,
    energie_gradients: list[float],
    pool: list[SparsePauliOp],
    iteration_number: int,
):
    """Pour l'instant, seulement les opérateurs d'excitations de qubit simple"""

    # Construction de l'opérateur
    operator = pool[int(np.argmax(np.abs(energie_gradients)))]

    # Construction de la porte devrait être fait comme dans le papier.
    theta = Parameter(f"θ{iteration_number}")
    gate = PauliEvolutionGate((1j * operator).simplify(), time=theta)

    # Trouver le support NE MARCHE PT PAS
    ansatz.compose(gate, inplace=True)

    return ansatz
