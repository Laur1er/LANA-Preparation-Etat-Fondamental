import pytest

import numpy as np
from scipy.linalg import expm

from qiskit.circuit import QuantumCircuit
from qiskit.quantum_info import Operator
from state_preparation import double_qubit_excitation_operator
from state_preparation.ceo.double_diff_spin import (
    DoubleExcitationDifferentSpinSupportBlock,
)


@pytest.mark.parametrize(
    ["support", "num_qubits", "gradients", "param_value", "type"],
    [
        [[0, 1, 2, 3], 4, [2, 2, 0], [np.pi, np.pi / 6], "mvp"],
        [[0, 1, 2, 3], 4, [2, 0, 0], [np.pi / 2, 0.69], "ovp+"],
        [[0, 1, 2, 3], 4, [-2, 0, 0], [0.37, np.pi], "ovp-"],
    ],
)
def test_double_diff_spin_qe_excitations(
    support: list[int],
    num_qubits: int,
    gradients: list[float],
    param_value: float,
    type: str,
):
    """Test qui s'assure que le circuit construit la bonne excitation."""
    block = DoubleExcitationDifferentSpinSupportBlock(support, num_qubits)
    circuit = QuantumCircuit(num_qubits)
    qe_circuit, param_added = block.improve_ansatz(circuit, gradients, 1)
    qe_circuit_param = qe_circuit.assign_parameters(param_value[:param_added])
    matrix_circuit = Operator(qe_circuit_param).to_matrix()

    # Trouver exactement l'évolution qui devrait ajouter
    qe0 = double_qubit_excitation_operator(support, num_qubits)
    qe1 = double_qubit_excitation_operator(
        [support[0], support[3], support[2], support[1]], num_qubits
    )
    if type == "mvp":
        generator = param_value[0] * qe0 + param_value[1] * qe1
    elif type == "ovp+":
        generator = param_value[0] * (qe0 + qe1)
    elif type == "ovp-":
        generator = param_value[0] * (qe0 - qe1)

    eig_vals, eig_vect = np.linalg.eig(generator.to_matrix())
    qe_exp = np.einsum(
        "ij,jk,lk->il",
        eig_vect,
        np.diag(np.exp(eig_vals)),
        eig_vect.conjugate(),
        optimize=True,
    )
    assert np.allclose(matrix_circuit, qe_exp)
