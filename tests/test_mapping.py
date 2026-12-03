"""
Tests de mapping.py (pytest).
"""

from qiskit.quantum_info import SparsePauliOp, anti_commutator

from state_preparation.hamiltonian import (
    annihilation_operators_with_jordan_wigner,
)


def test_annihilation_operators_with_jordan_wigner():
    """
    Vérifie que les opérateurs d'annihilation et de création respectent les relations d'anticommutation.
    """
    num_orbs = 4

    annihilation_operators = annihilation_operators_with_jordan_wigner(num_orbs)
    creation_operators = [op.adjoint() for op in annihilation_operators]

    zero_op = SparsePauliOp(["I" * num_orbs], [0])
    one_op = SparsePauliOp(["I" * num_orbs], [1])

    for i, ann_op_1 in enumerate(annihilation_operators):
        for j, ann_op_2 in enumerate(annihilation_operators[i:]):
            assert anti_commutator(ann_op_1, ann_op_2).simplify() == zero_op

    for i, cre_op_1 in enumerate(creation_operators):
        for j, cre_op_2 in enumerate(creation_operators[i:]):
            assert anti_commutator(cre_op_1, cre_op_2).simplify() == zero_op

    for i, ann_op in enumerate(annihilation_operators):
        for j, cre_op in enumerate(creation_operators):
            assert anti_commutator(ann_op, cre_op).simplify() == (i == j) * one_op
