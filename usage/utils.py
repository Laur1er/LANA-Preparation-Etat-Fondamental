import numpy as np

from dataclasses import dataclass


@dataclass
class MolecularData:
    """Données nécessaires à la construction de l'hamiltonien électronique."""

    nuclear_energy: float  # Répulsion nucléaire seule
    constant_energy: float  # Répulsion nucléaire + énergie des orbitales gelées (constante de l'hamiltonien)
    one_body: np.ndarray  # h_pq effectif, base d'orbitales de spin (espace actif)
    two_body: (
        np.ndarray
    )  # h_pqrs, convention des physiciens, base d'orbitales de spin (espace actif)
    n_electrons: int  # Nombre d'électrons dans l'espace actif
    frozen_orbitals: list[int]  # Indices des orbitales moléculaires gelées
    active_orbitals: list[int]  # Indices des orbitales moléculaires actives
    energy_hartree_fock: float
    energy_fci: float  # Énergie exacte dans l'espace actif (référence pour le VQE)
    density_matrix: (
        np.ndarray
    )  # Gardée pour servir de point de départ au calcul suivant
