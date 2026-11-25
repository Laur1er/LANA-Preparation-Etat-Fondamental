import pytest

import numpy as np

from qiskit.circuit import QuantumCircuit
from qiskit.quantum_info import Operator
from state_preparation import simple_qubit_excitation_operator
from state_preparation.ceo.single import SingleExcitationSupportBlock


@pytest.mark.parametrize(
    ["support", "num_qubits", "param_value"],
    [
        [[0, 1], 2, np.pi],
        [[2, 1], 5, np.pi / 3],
        [[3, 0], 4, 4 * np.pi / 3],
        [[0, 2], 3, 4 * np.pi / 6],
    ],
)
def test_single_qe_excitations(support: list[int], num_qubits: int, param_value: float):
    """Test qui s'assure que le circuit correspond bien à l'excitation simple."""
    block = SingleExcitationSupportBlock(support, num_qubits)
    circuit = QuantumCircuit(num_qubits)
    qe_circuit, _ = block.improve_ansatz(circuit, [10], 1)
    qe_circuit_param = qe_circuit.assign_parameters([param_value])
    matrix_circuit = Operator(qe_circuit_param).to_matrix()

    # Calcul de l'exponentielle exacte.
    qe = simple_qubit_excitation_operator(support, num_qubits)
    eig_vals, eig_vect = np.linalg.eig(qe.to_matrix())
    qe_exp = np.einsum(
        "ij,jk,lk->il",
        eig_vect,
        np.diag(np.exp(param_value * eig_vals)),
        eig_vect.conjugate(),
        optimize=True,
    )
    assert np.allclose(matrix_circuit, qe_exp)
