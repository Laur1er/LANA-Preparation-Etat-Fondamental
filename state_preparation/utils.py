from qiskit.circuit import Parameter


def make_parameter(param_ix: int) -> Parameter:
    """
    Crée le paramètre d'indice param_ix.
    """
    return Parameter(f"θ{param_ix:04d}")
