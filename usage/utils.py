"""
Les fonctions à compléter se trouvent dans les quatre scripts numérotés.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Pauli, Statevector
from qiskit.visualization import plot_bloch_vector


@dataclass
class Options:
    """Options de la ligne de commande."""

    no_plots: bool = False
    maxiter: int = 40
    shots: int = 1024
    seed: int = 8398


def parser(description):
    """Parser des options de la ligne de commande."""
    result = argparse.ArgumentParser(description=description)
    result.add_argument(
        "--no-plots", action="store_true", help="Exécuter sans figures."
    )
    result.add_argument(
        "--maxiter", type=int, default=40, help="Budget COBYLA (laboratoire 4)."
    )
    result.add_argument(
        "--shots", type=int, default=1024, help="Nombre de mesures par circuit."
    )
    result.add_argument("--seed", type=int, default=8398)
    return result


def launch(main, description):
    """Rouler le script principal main() avec les options de la ligne de commande."""
    options = Options(**vars(parser(description).parse_args()))
    try:
        main(options)
    except NotImplementedError as exc:
        print(f"Exercice à compléter : {exc}.")


def show_circuit(circuit, title, options):
    """Affiche le circuit quantique."""
    print(f'\n{title}\n{circuit.draw(output="text")}')
    if not options.no_plots:
        figure = circuit.draw(output="mpl")
        figure.suptitle(title)
    return circuit


def finish(options):
    """Afficher les figures seulement si l'option est choisie."""
    if not options.no_plots:
        plt.show()
