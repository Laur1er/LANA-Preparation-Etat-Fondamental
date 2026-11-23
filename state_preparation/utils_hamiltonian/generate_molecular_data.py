# Comme pyscf est seulement accessible via Linux, utiliser une machine virtuelle (Google Colab)
from pyscf import gto, scf

import numpy as np
import os


def create_molecule(mol: str, charge=0, basis="sto-3g") -> gto.M:
    """Create a molecule given a molecule string of type: H x y z; Li x y z; ..."""

    molecule = gto.M(
        atom=mol,
        basis=basis,  # Choix de base.
        charge=charge,  # Charge de la molécule.
        spin=0,  # Nombre d'électrons non-appariés.
        verbose=0,  # Explications lorsque RHF ne fonctionne pas.
    )

    return molecule


def generate_data(molecule: gto.M) -> tuple:
    """Generates nuclear energie, and the one and two body integrals for a specified molecule."""

    # Calcul des tenseurs en base d'orbitales atomiques
    one_body_ao = molecule.intor("int1e_kin") + molecule.intor(
        "int1e_nuc"
    )  # int1e: intégrale à 1 corp, kin: énergie cinétique, nuc: énergie nucléaire
    two_body_ao = molecule.intor(
        "int2e"
    )  # int2e: intégrale à deux corps. Convention des chimistes: h_prqs

    # Calcul de l'énergie des noyaux
    nuclear_energy = gto.energy_nuc(molecule)

    # Calcul des orbitales moléculaires avec SCF
    mean_field = scf.RHF(molecule).run()
    coefficients_ao = mean_field.mo_coeff

    # Transformer les tenseurs en base MO
    one_body_mo = np.einsum(
        "ai,bj,ab->ij", coefficients_ao, coefficients_ao, one_body_ao, optimize=True
    )
    two_body_mo = np.einsum(
        "ap,br,cs,dq,abcd->pqrs",
        coefficients_ao,
        coefficients_ao,
        coefficients_ao,
        coefficients_ao,
        two_body_ao,
        optimize=True,
    )  # Convention des physiciens: h_pqrs

    # Ajout des spins
    n_mo = one_body_mo.shape[0]  # Nombre d'orbitales moléculaires
    n_spin = 2 * n_mo

    # Spin sur tenseur à un corp
    one_body_mo_spin = np.kron(one_body_mo, np.eye(2))

    # Spin sur tenseur à deux corps
    two_body_mo_spin = np.zeros((n_spin, n_spin, n_spin, n_spin))
    two_body_mo_spin[0::2, 0::2, 0::2, 0::2] = two_body_mo
    two_body_mo_spin[0::2, 1::2, 0::2, 1::2] = two_body_mo
    two_body_mo_spin[1::2, 0::2, 1::2, 0::2] = two_body_mo
    two_body_mo_spin[1::2, 1::2, 1::2, 1::2] = two_body_mo

    return nuclear_energy, one_body_mo_spin, two_body_mo_spin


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
