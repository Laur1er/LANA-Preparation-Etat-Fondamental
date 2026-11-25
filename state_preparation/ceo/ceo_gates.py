"""
Ici, j'ai fait affaire avec Claude pour l'instant en attendant de comprendre les code de grey.

Ce fichier contient les circuits minimaux en CNOT pour l'exponentiation des CEOs (OVP et MVP).
Les circuits proviennent de https://github.com/mafaldaramoa/ceo-adapt-vqe, le projet du papier original,
mais sont adaptés aux conventions de ce projet:

    - Les opérateurs d'excitation de qubit T_{ij->kl} sont ceux de `operators.qubit_excitation`
      (anti-hermitiens, T_{ij->kl} = Q_k^† Q_l^† Q_i Q_j - h.c.).
    - Une porte d'excitation applique exp(θ T), comme dans `single.py`.
    - Les indices de qubits sont ceux de Qiskit (aucun changement d'endianness).

Coûts en CNOT:
    - OVP-CEO : 9 CNOTs  (exp(θ (T_1 ± T_2)))
    - MVP-CEO : 13 CNOTs (exp(Σ_k θ_k T_k), 2 ou 3 paramètres)
"""

from typing import Union, Sequence

import numpy as np

from qiskit.circuit import QuantumCircuit, Parameter, ParameterExpression

from ..operators.qubit_excitation import double_qubit_excitation_operator

ParamLike = Union[Parameter, ParameterExpression, float]

# Ordre des chaînes de Pauli dans le circuit MVP. Le caractère k agit sur le
# k-ième qubit du support (a, b, c, d). Le circuit _mvp_core applique
# exp(i t_j / 8 * P_j) pour chaque chaîne P_j (elles commutent toutes).
_MVP_STRINGS = ["YXXX", "XYXX", "YYXY", "XXXY", "YXYY", "XYYY", "YYYX", "XXYX"]


def _ovp_roles(
    source_orbs: Sequence[Sequence[int]], target_orbs: Sequence[Sequence[int]]
):
    """
    Attribue les rôles (a, b, c, d) aux spin-orbitales à partir des deux premières excitations:

        T_1 = T_{ac -> bd}      T_2 = T_{bc -> ad}

    c est la source commune et d la cible commune.
    """
    s1, s2 = set(source_orbs[0]), set(source_orbs[1])
    t1, t2 = set(target_orbs[0]), set(target_orbs[1])

    common_source = s1 & s2
    common_target = t1 & t2
    if len(common_source) != 1 or len(common_target) != 1:
        raise ValueError(
            "Les deux excitations d'un OVP-CEO doivent partager exactement une source et une cible. "
            f"Reçu: {source_orbs[:2]} -> {target_orbs[:2]}"
        )

    (c,) = common_source
    (d,) = common_target
    (a,) = s1 - {c}
    (b,) = t1 - {d}

    # Vérification: T_2 doit être T_{bc -> ad}
    if s2 != {b, c} or t2 != {a, d}:
        raise ValueError(
            "Les excitations ne sont pas de la forme T_{ac->bd}, T_{bc->ad}. "
            f"Reçu: {source_orbs[:2]} -> {target_orbs[:2]}"
        )
    return int(a), int(b), int(c), int(d)


def _ovp_core(qc: QuantumCircuit, a: int, b: int, c: int, d: int, theta: ParamLike):
    """
    Ajoute à qc le circuit (9 CNOTs) implémentant exp(-θ (T_{ac->bd} - T_{bc->ad})).
    """
    qc.cx(a, b)
    qc.cx(c, d)
    qc.cx(a, c)

    qc.h(b)
    qc.h(d)

    qc.ry(+theta / 2, a)
    qc.cx(a, d)

    qc.ry(-theta / 2, a)
    qc.cx(a, b)

    qc.ry(+theta / 2, a)
    qc.cx(a, d)

    qc.ry(-theta / 2, a)
    qc.cx(a, c)

    qc.h(d)

    qc.rz(np.pi / 2, a)
    qc.ry(-np.pi / 2, b)
    qc.rz(-np.pi / 2, b)

    qc.cx(a, b)
    qc.cx(c, d)

    qc.rz(-np.pi / 2, b)

    # Les rz de Qiskit (exp(-iφZ/2)) introduisent une phase globale de e^{iπ/4}: on la retire
    # pour que le circuit soit exactement l'exponentielle de l'opérateur.
    qc.global_phase -= np.pi / 4


def ovp_ceo_circuit(
    source_orbs: Sequence[Sequence[int]],
    target_orbs: Sequence[Sequence[int]],
    theta: ParamLike,
    num_qubits: int,
    ceo_type: str,
) -> QuantumCircuit:
    """
    Construit le circuit de l'OVP-CEO (un seul paramètre, 9 CNOTs):

        "sum"  : exp(θ (T_1 + T_2))
        "diff" : exp(θ (T_1 - T_2))

    où T_1 = T_{source_orbs[0] -> target_orbs[0]} et T_2 = T_{source_orbs[1] -> target_orbs[1]}.
    Seules les deux premières excitations des listes sont utilisées; le circuit est le même
    peu importe le support (spins différents ou même spin) et l'ordre des indices.

    Args:
        source_orbs: les spin-orbitales d'où les électrons sont retirés, ex. [[i, j], [i, l]].
        target_orbs: les spin-orbitales où les électrons sont ajoutés, ex. [[k, l], [j, k]].
        theta: le paramètre de la porte.
        num_qubits: le nombre de qubits du circuit.
        ceo_type: "sum" ou "diff".

    Retour:
        Le QuantumCircuit implémentant l'OVP-CEO.
    """
    if ceo_type not in ("sum", "diff"):
        raise ValueError(f"ceo_type doit être 'sum' ou 'diff', reçu '{ceo_type}'.")

    a, b, c, d = _ovp_roles(source_orbs, target_orbs)
    qc = QuantumCircuit(num_qubits)

    if ceo_type == "diff":
        # _ovp_core(a,b,c,d,-θ) = exp(θ (T_1 - T_2))
        _ovp_core(qc, a, b, c, d, -theta)
    else:
        # Avec (a,b,c,d) -> (d,c,b,a): T_1 -> -T_1 et T_2 -> T_2, donc
        # _ovp_core(d,c,b,a,θ) = exp(θ (T_1 + T_2))
        _ovp_core(qc, d, c, b, a, theta)

    return qc


def _mvp_core(
    qc: QuantumCircuit, a: int, b: int, c: int, d: int, t: Sequence[ParamLike]
):
    """
    Ajoute à qc le circuit (13 CNOTs) implémentant Π_j exp(i t_j / 8 * P_j), où P_j est
    _MVP_STRINGS[j] agissant sur les qubits (a, b, c, d).
    """
    qc.rz(-np.pi / 2, a)
    qc.cx(a, d)
    qc.cx(a, c)
    qc.cx(a, b)
    qc.h(a)

    qc.rz(-2 * t[0] / 8, a)
    qc.cx(b, a)

    qc.rz(-2 * t[1] / 8, a)
    qc.cx(d, a)

    qc.rz(2 * t[2] / 8, a)
    qc.cx(b, a)

    qc.rz(-2 * t[3] / 8, a)
    qc.rz(-np.pi / 2, c)
    qc.cx(c, a)

    qc.rz(+2 * t[4] / 8, a)
    qc.cx(b, a)

    qc.rz(+2 * t[5] / 8, a)
    qc.cx(d, a)

    qc.rz(2 * t[6] / 8, a)
    qc.cx(b, a)

    qc.rz(-2 * t[7] / 8, a)

    qc.h(a)
    qc.cx(a, b)
    qc.cx(a, c)
    qc.cx(a, d)
    qc.rz(np.pi / 2, c)

    # Même correction de phase globale que pour _ovp_core.
    qc.global_phase -= np.pi / 4


def _mvp_signs(
    qubits: Sequence[int], source: Sequence[int], target: Sequence[int]
) -> np.ndarray:
    """
    Retourne s_j tel que T_{source -> target} = Σ_j (i s_j / 8) P_j, avec P_j = _MVP_STRINGS[j]
    agissant sur `qubits`. Les s_j valent 0 ou ±1.
    """
    local = {q: k for k, q in enumerate(qubits)}
    local_support = (
        local[source[0]],
        local[source[1]],
        local[target[0]],
        local[target[1]],
    )
    op = double_qubit_excitation_operator(local_support, 4).simplify()

    # Qiskit: le label est little-endian, le caractère k de nos chaînes agit sur le qubit local k.
    coeffs = {label[::-1]: coeff for label, coeff in op.to_list()}
    signs = np.zeros(len(_MVP_STRINGS))
    for j, string in enumerate(_MVP_STRINGS):
        coeff = coeffs.get(string, 0.0)
        assert (
            abs(np.real(coeff)) < 1e-12
        ), "Une excitation de qubit doit être anti-hermitienne."
        signs[j] = int(np.round(8 * np.imag(coeff)))
    return signs


def mvp_ceo_circuit(
    source_orbs: Sequence[Sequence[int]],
    target_orbs: Sequence[Sequence[int]],
    params: Sequence[ParamLike],
    num_qubits: int,
) -> QuantumCircuit:
    """
    Construit le circuit du MVP-CEO (13 CNOTs, peu importe le nombre de paramètres):

        exp(Σ_k θ_k T_k),   T_k = T_{source_orbs[k] -> target_orbs[k]}

    Toutes les excitations doivent agir sur les 4 mêmes spin-orbitales. Fonctionne avec
    2 paramètres (support de spins différents) ou 3 paramètres (support de même spin).
    params[k] est associé à (source_orbs[k], target_orbs[k]).

    Args:
        source_orbs: les spin-orbitales d'où les électrons sont retirés pour chaque excitation.
        target_orbs: les spin-orbitales où les électrons sont ajoutés pour chaque excitation.
        params: un paramètre par excitation.
        num_qubits: le nombre de qubits du circuit.

    Retour:
        Le QuantumCircuit implémentant le MVP-CEO.
    """
    if not (len(source_orbs) == len(target_orbs) == len(params)):
        raise ValueError(
            "source_orbs, target_orbs et params doivent avoir la même longueur. "
            f"Reçu: {len(source_orbs)}, {len(target_orbs)}, {len(params)}."
        )

    qubits = sorted(set(source_orbs[0]) | set(target_orbs[0]))
    if len(qubits) != 4:
        raise ValueError(
            "Une excitation double doit agir sur 4 spin-orbitales distinctes."
        )
    for src, tgt in zip(source_orbs, target_orbs):
        if sorted(set(src) | set(tgt)) != qubits:
            raise ValueError(
                "Toutes les excitations d'un MVP-CEO doivent agir sur le même support."
            )

    # Σ_k θ_k T_k = Σ_j (i t_j / 8) P_j, avec t_j = Σ_k s_kj θ_k
    t = [0.0] * len(_MVP_STRINGS)
    for src, tgt, theta in zip(source_orbs, target_orbs, params):
        for j, s in enumerate(_mvp_signs(qubits, src, tgt)):
            if s != 0:
                t[j] = t[j] + int(s) * theta

    qc = QuantumCircuit(num_qubits)
    _mvp_core(qc, *qubits, t)
    return qc
