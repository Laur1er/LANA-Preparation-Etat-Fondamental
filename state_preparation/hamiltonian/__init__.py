"""
Construction de l'hamiltonien qubit d'une molécule.

    - annihilation_operators_with_jordan_wigner : opérateurs d'annihilation fermioniques
      sous la transformation de Jordan-Wigner;
    - build_qubit_hamiltonian : hamiltonien qubit à partir des intégrales à 1 et 2 corps.
"""

from .hamiltonian import build_qubit_hamiltonian
from .mapping import annihilation_operators_with_jordan_wigner