"""
Génération des données moléculaires de H2O pour une prolongation symétrique des liaisons O-H.

Pour chaque distance O-H, le script calcule et sauvegarde (format .npz) :
    - l'énergie de répulsion nucléaire ;
    - le tenseur à un corps h_pq en base d'orbitales de spin ;
    - le tenseur à deux corps h_pqrs (convention des physiciens) en base d'orbitales de spin ;
    - l'énergie Hartree-Fock (RHF) et l'énergie exacte (FCI) dans l'espace actif.

Réduction du nombre de qubits (espace actif) :
    - par défaut, l'orbitale de cœur O 1s est gelée (doublement occupée)     -> 12 qubits ;
    - avec --freeze-lone-pair, le doublet libre hors du plan (O 2p_y) l'est aussi -> 10 qubits.
Les orbitales gelées sont absorbées dans une énergie constante et dans un h_pq effectif.

Géométrie : l'angle H-O-H est fixé à sa valeur d'équilibre expérimentale (104.5°)
et les deux liaisons O-H sont étirées en même temps.

Utilisation :
    python generate_h2o_data.py
    python generate_h2o_data.py --start 0.6 --stop 3.0 --step 0.1 --basis sto-3g
    python generate_h2o_data.py --freeze-lone-pair
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from .utils import MolecularData

from pyscf import fci, gto, scf

# Géométrie d'équilibre expérimentale de l'eau
EQUILIBRIUM_BOND_LENGTH = 0.9584  # Å
EQUILIBRIUM_ANGLE = 104.45  # degrés


def water_geometry(bond_length: float, angle: float = EQUILIBRIUM_ANGLE) -> str:
    """Retourne la géométrie de H2O (format PySCF) dans le plan xz, O à l'origine.

    Les deux H sont placés symétriquement par rapport à l'axe z.
    """
    half_angle = np.deg2rad(angle) / 2
    x = bond_length * np.sin(half_angle)
    z = bond_length * np.cos(half_angle)
    return f"O 0 0 0; H {x:.10f} 0 {z:.10f}; H {-x:.10f} 0 {z:.10f}"


def create_molecule(
    atom: str, basis: str = "sto-3g", charge: int = 0, spin: int = 0
) -> gto.Mole:
    """Construit un objet Mole PySCF (coordonnées en Å)."""
    return gto.M(
        atom=atom,
        basis=basis,
        charge=charge,
        spin=spin,  # Nombre d'électrons non appariés
        unit="Angstrom",
        verbose=0,
    )


def run_hartree_fock(
    molecule: gto.Mole, initial_guess: np.ndarray | None = None
) -> scf.hf.RHF:
    """Calcule RHF. Une densité initiale (géométrie précédente) aide à la convergence."""
    mean_field = scf.RHF(molecule)
    mean_field.max_cycle = 200
    mean_field.kernel(dm0=initial_guess)

    if not mean_field.converged:
        raise RuntimeError("Le calcul RHF n'a pas convergé.")
    return mean_field


def spatial_to_spin_orbitals(
    one_body: np.ndarray, two_body_phys: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Passe des orbitales spatiales aux orbitales de spin (ordre entrelacé α, β, α, β, ...).

    Pour <pq|rs> (convention des physiciens), p et r partagent le même spin, tout comme q et s.
    """
    n_mo = one_body.shape[0]
    n_spin = 2 * n_mo

    one_body_spin = np.kron(one_body, np.eye(2))

    two_body_spin = np.zeros((n_spin,) * 4)
    for sigma in (0, 1):  # spin de l'électron 1 (indices p, r)
        for tau in (0, 1):  # spin de l'électron 2 (indices q, s)
            two_body_spin[sigma::2, tau::2, sigma::2, tau::2] = two_body_phys

    return one_body_spin, two_body_spin


def find_lone_pair_orbital(
    molecule: gto.Mole, coefficients: np.ndarray, n_occupied: int
) -> int:
    """Indice de l'orbitale occupée correspondant au doublet libre hors du plan (O 2p_y).

    La molécule étant dans le plan xz, cette orbitale est (par symétrie) purement O 2p_y.
    On l'identifie par son caractère plutôt que par son indice, car l'ordre des
    énergies orbitalaires change avec la distance O-H.
    """
    ao_2py = molecule.search_ao_label("O 2py")
    weights = np.sum(coefficients[ao_2py, :n_occupied] ** 2, axis=0)
    return int(np.argmax(weights))


def build_active_space(
    one_body_mo: np.ndarray,
    two_body_mo_chem: np.ndarray,
    frozen: list[int],
    active: list[int],
) -> tuple[float, np.ndarray, np.ndarray]:
    """Absorbe les orbitales gelées (doublement occupées) dans une constante et un h_pq effectif.

    E_gel   = sum_c 2 h_cc + sum_{c,d} [2 (cc|dd) - (cd|dc)]
    h'_pq   = h_pq + sum_c [2 (pq|cc) - (pc|cq)]
    """
    c = np.array(frozen, dtype=int)
    a = np.array(active, dtype=int)

    frozen_energy = (
        2 * np.trace(one_body_mo[np.ix_(c, c)])
        + np.einsum("ccdd->", 2 * two_body_mo_chem[np.ix_(c, c, c, c)])
        - np.einsum("cddc->", two_body_mo_chem[np.ix_(c, c, c, c)])
    )

    coulomb = np.einsum("pqcc->pq", two_body_mo_chem[np.ix_(a, a, c, c)])
    exchange = np.einsum("pccq->pq", two_body_mo_chem[np.ix_(a, c, c, a)])
    one_body_active = one_body_mo[np.ix_(a, a)] + 2 * coulomb - exchange
    two_body_active = two_body_mo_chem[np.ix_(a, a, a, a)]

    return float(frozen_energy), one_body_active, two_body_active


def generate_molecule_data(
    molecule: gto.Mole,
    freeze_core: bool = True,
    freeze_lone_pair: bool = False,
    initial_guess: np.ndarray | None = None,
) -> MolecularData:
    """Calcule la constante d'énergie, les intégrales à 1 et 2 corps (espace actif), E_HF et E_FCI."""
    mean_field = run_hartree_fock(molecule, initial_guess)
    coefficients = mean_field.mo_coeff  # C_{μi} : orbitales atomiques -> moléculaires
    n_mo = coefficients.shape[1]
    n_occupied = molecule.nelectron // 2

    # Intégrales en base d'orbitales atomiques
    one_body_ao = molecule.intor("int1e_kin") + molecule.intor("int1e_nuc")  # T + V_ne
    two_body_ao = molecule.intor("int2e")  # (μν|λσ), convention des chimistes

    # Transformation vers la base d'orbitales moléculaires
    one_body_mo = coefficients.T @ one_body_ao @ coefficients
    two_body_mo_chem = np.einsum(
        "abcd,ap,bq,cr,ds->pqrs",
        two_body_ao,
        coefficients,
        coefficients,
        coefficients,
        coefficients,
        optimize=True,
    )  # (pq|rs)

    # Choix de l'espace actif
    frozen = []
    if freeze_core:
        frozen.append(0)  # O 1s : orbitale de plus basse énergie
    if freeze_lone_pair:
        frozen.append(find_lone_pair_orbital(molecule, coefficients, n_occupied))
    frozen = sorted(set(frozen))
    active = [i for i in range(n_mo) if i not in frozen]
    n_electrons = molecule.nelectron - 2 * len(frozen)

    frozen_energy, one_body_active, two_body_active_chem = build_active_space(
        one_body_mo, two_body_mo_chem, frozen, active
    )
    constant_energy = molecule.energy_nuc() + frozen_energy

    # Référence exacte (FCI) dans l'espace actif
    energy_fci, _ = fci.direct_spin1.kernel(
        one_body_active,
        two_body_active_chem,
        len(active),
        n_electrons,
        ecore=constant_energy,
    )

    two_body_active_phys = two_body_active_chem.transpose(
        0, 2, 1, 3
    )  # <pq|rs> = (pr|qs)
    one_body_spin, two_body_spin = spatial_to_spin_orbitals(
        one_body_active, two_body_active_phys
    )

    return MolecularData(
        nuclear_energy=molecule.energy_nuc(),
        constant_energy=constant_energy,
        one_body=one_body_spin,
        two_body=two_body_spin,
        n_electrons=n_electrons,
        frozen_orbitals=frozen,
        active_orbitals=active,
        energy_hartree_fock=mean_field.e_tot,
        energy_fci=float(energy_fci),
        density_matrix=mean_field.make_rdm1(),
    )


#  Programme principal
def parse_arguments() -> argparse.Namespace:
    """Lit les arguments de la ligne de commande (distances, base, orbitales gelées, sortie)."""
    parser = argparse.ArgumentParser(
        description="Génère les données de H2O pour une élongation symétrique O-H."
    )
    parser.add_argument(
        "--start", type=float, default=0.5, help="Distance O-H initiale (Å)"
    )
    parser.add_argument(
        "--stop", type=float, default=3.0, help="Distance O-H finale (Å)"
    )
    parser.add_argument("--step", type=float, default=0.1, help="Pas (Å)")
    parser.add_argument(
        "--angle", type=float, default=EQUILIBRIUM_ANGLE, help="Angle H-O-H (degrés)"
    )
    parser.add_argument(
        "--basis", type=str, default="sto-3g", help="Base d'orbitales atomiques"
    )
    parser.add_argument("--charge", type=int, default=0, help="Charge de la molécule")
    parser.add_argument(
        "--no-frozen-core", action="store_true", help="Ne pas geler l'orbitale O 1s"
    )
    parser.add_argument(
        "--freeze-lone-pair",
        action="store_true",
        help="Geler aussi le doublet libre hors du plan (O 2p_y)",
    )
    parser.add_argument(
        "--output", type=Path, default=Path("data/h2o"), help="Dossier de sortie"
    )
    return parser.parse_args()


def main() -> None:
    """Génère et sauvegarde les données moléculaires pour chaque distance O-H."""
    args = parse_arguments()
    args.output.mkdir(parents=True, exist_ok=True)

    distances = np.round(np.arange(args.start, args.stop + args.step / 2, args.step), 4)

    density_guess = None
    for distance in distances:
        molecule = create_molecule(
            water_geometry(distance, args.angle), basis=args.basis, charge=args.charge
        )
        data = generate_molecule_data(
            molecule,
            freeze_core=not args.no_frozen_core,
            freeze_lone_pair=args.freeze_lone_pair,
            initial_guess=density_guess,
        )
        density_guess = data.density_matrix

        np.savez(
            args.output / f"h2o_distance_{distance:.2f}.npz",
            distance=distance,
            angle=args.angle,
            basis=args.basis,
            nuclear_energy=data.nuclear_energy,
            constant_energy=data.constant_energy,
            one_body=data.one_body,
            two_body=data.two_body,
            n_electrons=data.n_electrons,
            frozen_orbitals=data.frozen_orbitals,
            active_orbitals=data.active_orbitals,
            energy_hartree_fock=data.energy_hartree_fock,
            energy_fci=data.energy_fci,
        )
        print(
            f"{distance:>10.2f} {data.energy_hartree_fock:>16.8f} "
            f"{data.energy_fci:>16.8f} {data.constant_energy:>14.8f}"
        )

    n_spin = data.one_body.shape[0]
    print(
        f"Espace actif : {data.n_electrons} électrons dans {n_spin // 2} orbitales spatiales "
        f"-> {n_spin} qubits | fichiers dans {args.output}/"
    )


if __name__ == "__main__":
    main()
