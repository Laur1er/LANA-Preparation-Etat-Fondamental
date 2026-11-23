"""Vérifie que les circuits des blocs CEO implémentent exactement exp(sum_k θ_k T_k)."""

import numpy as np
import pytest
from scipy.linalg import expm

from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator

from state_preparation.ceo import (
    SingleExcitationSupportBlock,
    DoubleDifferentSpinSupportOp,
    DoubleSameSpinSupportOp,
)
from state_preparation.ceo.ceo_gates import ovp_ceo_gate

NUM_QUBITS = 6


def _check(block, gradients, expected_qes, expected_params, rng):
    """Ajoute le bloc à un circuit vide et compare à l'exponentielle exacte."""
    qc = QuantumCircuit(NUM_QUBITS)
    qc, nb_added = block.improve_ansatz(qc, gradients, 0)
    assert nb_added == expected_params == qc.num_parameters

    thetas = rng.normal(size=nb_added)
    unitary = Operator(qc.assign_parameters(thetas)).data

    # Le générateur attendu : chaque groupe de QEs partage un paramètre (OVP) ou non (MVP).
    generator = sum(
        theta * sum(block.qes[k].to_matrix() for k in group)
        for theta, group in zip(thetas, expected_qes)
    )
    # Un OVP peut être exp(θ(T_i + T_j)) ou exp(θ(T_i - T_j)) : on accepte les deux.
    candidates = [generator]
    if expected_params == 1 and len(expected_qes[0]) == 2:
        i, j = expected_qes[0]
        candidates.append(thetas[0] * (block.qes[i] - block.qes[j]).to_matrix())
    assert any(np.allclose(unitary, expm(g)) for g in candidates)


def test_single():
    rng = np.random.default_rng(1)
    _check(SingleExcitationSupportBlock((1, 3), NUM_QUBITS), [0.3], [[0]], 1, rng)


@pytest.mark.parametrize(
    "gradients, groups, nb",
    [
        ([0.2, 0.1], [[0], [1]], 2),  # MVP
        ([0.2, -0.1], [[0], [1]], 2),  # MVP
        ([0.2, 0.0], [[0, 1]], 1),  # OVP+
    ],
)
def test_double_different_spin(gradients, groups, nb):
    rng = np.random.default_rng(2)
    block = DoubleDifferentSpinSupportOp((0, 3, 4, 5), NUM_QUBITS)
    _check(block, gradients, groups, nb, rng)


@pytest.mark.parametrize("sign", [+1, -1])
def test_ovp_gate_sign(sign):
    """La porte OVP implémente exp(θ (T1 + sign T2)) sur (a1, b1, a2, b2)."""
    block = DoubleDifferentSpinSupportOp((0, 1, 2, 3), 4)
    gate, theta = ovp_ceo_gate(0, sign=sign)
    qc = QuantumCircuit(4)
    qc.append(gate, range(4))
    t = 0.7
    expected = expm(t * (block.qes[0] + sign * block.qes[1]).to_matrix())
    assert np.allclose(Operator(qc.assign_parameters([t])).data, expected)


@pytest.mark.parametrize(
    "gradients, groups, nb",
    [
        ([0.1, 0.2, 0.3], [[0], [2], [1]], 3),
        ([0.1, 0.2, 0.0], [[0], [1]], 2),
        ([0.1, 0.0, 0.3], [[0], [2]], 2),
        ([0.0, 0.2, 0.3], [[1], [2]], 2),
        ([0.1, 0.0, 0.0], [[0, 2]], 1),
        ([0.0, 0.2, 0.0], [[0, 1]], 1),
        ([0.0, 0.0, 0.3], [[0, 2]], 1),
    ],
)
def test_double_same_spin(gradients, groups, nb):
    rng = np.random.default_rng(4)
    block = DoubleSameSpinSupportOp((0, 2, 4, 5), NUM_QUBITS)
    _check(block, gradients, groups, nb, rng)


def test_parameter_order_beyond_ten():
    """Qiskit trie les paramètres par nom : θ10 ne doit pas passer avant θ2."""
    block = SingleExcitationSupportBlock((0, 2), NUM_QUBITS)
    qc = QuantumCircuit(NUM_QUBITS)
    for ix in range(12):
        qc, _ = block.improve_ansatz(qc, [1.0], ix)
    names = [p.name for p in qc.parameters]
    assert names == sorted(names, key=lambda s: int(s[1:]))
