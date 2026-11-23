"""
Circuits efficaces pour les opérateurs CEO doubles (OVP et MVP) sur 4 qubits.

Qubits locaux (dans l'ordre où la porte est appliquée sur le support) :
    0 = a1, 1 = b1, 2 = a2, 3 = b2
Excitations de qubits implémentées :
    T1 = T(a1 b1 -> a2 b2)   (|0011> <-> |1100>)
    T2 = T(a1 b2 -> a2 b1)   (|1001> <-> |0110>)
Les portes implémentent exp(θ T), comme PauliEvolutionGate(1j * T, time=θ).
"""

from qiskit.circuit import Gate, Parameter, QuantumCircuit


def make_parameter(param_ix: int) -> Parameter:
    """
    Crée le paramètre d'indice param_ix.
    """
    return Parameter(f"θ{param_ix:04d}")


def ovp_ceo_gate(param_ix: int, sign: int = +1) -> tuple[Gate, Parameter]:
    """
    OVP-CEO : exp(θ (T1 + sign * T2)), 9 CNOT.
    sign = +1 -> cible a1 ; sign = -1 -> cible b1 (rôles de a et b échangés).
    """
    assert sign in (+1, -1)
    theta = make_parameter(param_ix)
    qc = QuantumCircuit(4, name=f"OVP{'+' if sign > 0 else '-'}")

    if sign > 0:
        t, c_a, c_b = 0, 2, 3  # cible a1, contrôles a2', b2'
        v = [(1, 3), (0, 1)]  # CX(b1->b2), CX(a1->b1)
        merged_ctrl = c_a  # CX(a1->a2) fusionné avec CZ(a2', a1)
        other_ctrl = c_b
    else:
        t, c_a, c_b = 1, 2, 3  # cible b1
        v = [(0, 2), (1, 0)]  # CX(a1->a2), CX(b1->a1)
        merged_ctrl = c_b  # CX(b1->b2) fusionné avec CZ(b2', b1)
        other_ctrl = c_a

    # --- V (2 CNOT) ---
    for c, tg in v:
        qc.cx(c, tg)

    # --- CX(t -> merged_ctrl) puis CZ(merged_ctrl, t)  ==  S_t · CY(t -> merged_ctrl) : 1 CNOT ---
    qc.s(t)
    qc.sdg(merged_ctrl)
    qc.cx(t, merged_ctrl)
    qc.s(merged_ctrl)

    # --- CCRy(-2θ) restant : 4 rotations, 3 CZ ---
    qc.ry(theta / 2, t)
    qc.cz(other_ctrl, t)
    qc.ry(-theta / 2, t)
    qc.cz(merged_ctrl, t)
    qc.ry(theta / 2, t)
    qc.cz(other_ctrl, t)
    qc.ry(-theta / 2, t)

    # --- V† (3 CNOT) ---
    qc.cx(t, merged_ctrl)
    for c, tg in reversed(v):
        qc.cx(c, tg)

    return qc.to_gate(), theta


def mvp_ceo_gate(param_ix: int) -> tuple[Gate, tuple[Parameter, Parameter]]:
    """
    MVP-CEO : exp(θ1 T1 + θ2 T2), 13 CNOT.
    Cible a1, contrôles a2' = a1^a2, b2' = b1^b2, b1' = a1^b1.
    """
    th1 = make_parameter(param_ix)
    th2 = make_parameter(param_ix + 1)
    s = (th1 + th2) / 4
    d = (th1 - th2) / 4

    qc = QuantumCircuit(4, name="MVP")
    t, b1, a2, b2 = 0, 1, 2, 3

    # --- V (2 CNOT) + fusion CX(a1->a2)·CZ(a2', a1) (1 CNOT) ---
    qc.cx(b1, b2)
    qc.cx(t, b1)
    qc.s(t)
    qc.sdg(a2)
    qc.cx(t, a2)
    qc.s(a2)

    # --- Code de Gray : CZ sur a2', b2', a2', b1', a2', b2', a2', b1' ---
    # (le premier CZ est déjà dans la fusion)
    gray = [None, b2, a2, b1, a2, b2, a2, b1]
    angles = [s, -s, s, d, -d, d, -d, -s]
    for ctrl, ang in zip(gray, angles):
        if ctrl is not None:
            qc.cz(ctrl, t)
        qc.ry(ang, t)

    # --- V† (3 CNOT) ---
    qc.cx(t, a2)
    qc.cx(t, b1)
    qc.cx(b1, b2)

    return qc.to_gate(), (th1, th2)
