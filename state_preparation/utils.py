import numpy as np
import os

from qiskit.circuit import Gate, Parameter, QuantumCircuit


def make_parameter(param_ix: int) -> Parameter:
    """
    Crée le paramètre d'indice param_ix.
    """
    return Parameter(f"θ{param_ix:04d}")


def export(data: tuple, output_dir: str, filename) -> None:
    """Exports data onto an .npz file."""

    # Créer le dossier de sortie s'il n'existe pas
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # Création du path
    filepath = os.path.join(output_dir, filename)

    # Sauvegarder avec open() pour garder la structure exacte
    with open(filepath, "wb") as f:
        for items in data:
            np.save(f, items)
