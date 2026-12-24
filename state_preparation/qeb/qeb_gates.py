"""
Circuits minimaux en CNOT pour les excitations de qubits (QEB-ADAPT-VQE).

Référence : Yordanov, Arvidsson-Shukur et Barnes, « Efficient quantum circuits
for quantum computational chemistry », Phys. Rev. A 102, 062612 (2020).

Conventions (les mêmes que `operators.qubit_excitation`) :
    - T_{a->b}   = Q_b^† Q_a - h.c.
    - T_{ab->cd} = Q_a Q_b Q_c^† Q_d^† - h.c.
    - Une porte d'excitation applique exp(θ T), à une phase globale près.

Coûts en CNOT :
    - excitation simple : 2 CNOT
    - excitation double : 13 CNOT
"""

import numpy as np

from qiskit.circuit import QuantumCircuit

from ..ceo.ceo_gates import ParamLike, mvp_ceo_circuit


def single_qubit_excitation_circuit(
    support: tuple[int, int], theta: ParamLike, num_qubits: int
) -> QuantumCircuit:
    """
    Circuit à 2 CNOT qui applique exp(θ T_{a->b}).

    T_{a->b} = i/2 (Y_a X_b - X_a Y_b). La conjugaison par S_b le ramène à une
    rotation XX + YY, qui se fait avec deux CNOT.

    Args:
        support: (a, b), l'excitation déplace l'électron du qubit a vers le qubit b.
        theta: le paramètre de la porte.
        num_qubits: le nombre de qubits du circuit.

    Retour:
        Le QuantumCircuit implémentant l'excitation simple.
    """
    a, b = support
    qc = QuantumCircuit(num_qubits)

    qc.sdg(b)
    qc.rx(np.pi / 2, a)
    qc.rx(np.pi / 2, b)
    qc.cx(a, b)
    qc.rx(theta, a)
    qc.rz(theta, b)
    qc.cx(a, b)
    qc.rx(-np.pi / 2, a)
    qc.rx(-np.pi / 2, b)
    qc.s(b)

    return qc


def double_qubit_excitation_circuit(
    support: tuple[int, int, int, int], theta: ParamLike, num_qubits: int
) -> QuantumCircuit:
    """
    Circuit à 13 CNOT qui applique exp(θ T_{ab->cd}).

    C'est le circuit MVP-CEO avec une seule excitation : sur un support de
    4 qubits, il coûte 13 CNOT, peu importe le nombre d'excitations combinées.

    Args:
        support: (a, b, c, d), l'excitation déplace les électrons de (a, b) vers (c, d).
        theta: le paramètre de la porte.
        num_qubits: le nombre de qubits du circuit.

    Retour:
        Le QuantumCircuit implémentant l'excitation double.
    """
    a, b, c, d = support
    return mvp_ceo_circuit([(a, b)], [(c, d)], [theta], num_qubits)
