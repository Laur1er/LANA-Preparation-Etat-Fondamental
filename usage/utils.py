"""
Outils communs aux scripts de usage/ : configuration (config.json), arguments de la
ligne de commande, chargement des données, construction de l'hamiltonien et écriture CSV.
"""

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from state_preparation import CEOPool, QEBPool
from state_preparation.hamiltonian import (
    build_qubit_hamiltonian,
    annihilation_operators_with_jordan_wigner,
)

#  Configuration
CONFIG_PATH = Path(__file__).with_name("config.json")


def load_config(path: Path = CONFIG_PATH) -> dict:
    """Lit le fichier de configuration JSON (chemins, paramètres, styles des figures)."""
    with open(path, encoding="utf-8") as file:
        return json.load(file)


CONFIG = load_config()

# Pools d'opérateurs comparés dans les scripts
POOLS = {"CEO": CEOPool, "QEB": QEBPool}


#  Arguments de la ligne de commande
def make_parser(
    description: str,
    input_default: str | None = None,
    output_default: str | None = None,
    begin: bool = False,
) -> argparse.ArgumentParser:
    """
    Crée un parser avec les arguments communs aux scripts. --input et --output sont
    ajoutés si une valeur par défaut est donnée (habituellement un chemin de CONFIG["paths"]),
    --begin si begin est vrai. Chaque script ajoute ensuite ses arguments propres.
    """
    parser = argparse.ArgumentParser(description=description)
    if input_default is not None:
        parser.add_argument(
            "--input",
            type=Path,
            default=Path(input_default),
            help=f"Dossier d'entrée (défaut : {input_default})",
        )
    if output_default is not None:
        parser.add_argument(
            "--output",
            type=Path,
            default=Path(output_default),
            help=f"Dossier de sortie (défaut : {output_default})",
        )
    if begin:
        parser.add_argument(
            "--begin",
            type=int,
            default=1,
            help="Numéro du fichier de départ (1 = premier)",
        )
    return parser


#  Données moléculaires
@dataclass
class MolecularData:
    """Données nécessaires à la construction de l'hamiltonien électronique."""

    nuclear_energy: float  # Répulsion nucléaire seule
    constant_energy: float  # Répulsion nucléaire + énergie des orbitales gelées (constante de l'hamiltonien)
    one_body: np.ndarray  # h_pq effectif, base d'orbitales de spin (espace actif)
    two_body: np.ndarray  # h_pqrs, convention des physiciens, base d'orbitales de spin (espace actif)
    n_electrons: int  # Nombre d'électrons dans l'espace actif
    frozen_orbitals: list[int]  # Indices des orbitales moléculaires gelées
    active_orbitals: list[int]  # Indices des orbitales moléculaires actives
    energy_hartree_fock: float
    energy_fci: float  # Énergie exacte dans l'espace actif (référence pour le VQE)
    density_matrix: np.ndarray  # Gardée pour servir de point de départ au calcul suivant


def load_h2o_data(folder: Path) -> list[dict]:
    """Charge tous les fichiers h2o_distance_*.npz du dossier, triés par distance O-H."""
    data = []
    for filename in folder.glob("h2o_distance_*.npz"):
        with np.load(filename) as file:
            data.append({key: file[key] for key in file.files})
    if not data:
        raise FileNotFoundError(f"Aucun fichier h2o_distance_*.npz dans {folder}")
    data.sort(key=lambda d: float(d["distance"]))
    return data


def build_hamiltonian(config: dict):
    """Construit l'hamiltonien qubit (Jordan-Wigner) d'une configuration chargée."""
    one_body = np.array(config["one_body"])
    two_body = np.array(config["two_body"])
    annihilation_ops = annihilation_operators_with_jordan_wigner(one_body.shape[0])
    creation_ops = [op.adjoint() for op in annihilation_ops]
    return build_qubit_hamiltonian(one_body, two_body, annihilation_ops, creation_ops)


#  Écriture des résultats
def write_csv(path: Path, rows: list[dict]) -> None:
    """Écrit une liste de dictionnaires dans un CSV (une ligne par dictionnaire)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
