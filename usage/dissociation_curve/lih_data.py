import os

import numpy as np

from utils_hamiltonian.generate_molecular_data import (
    generate_molecule_data,
    create_molecule,
)

STEPS = 0.05
INITIAL_DISTANCE = 0.05
FINAL_DISTANCE = 4
BASIS = "sto-3g"
CHARGE = 0

os.makedirs("data/lih", exist_ok=True)

distances = np.round(np.arange(INITIAL_DISTANCE, FINAL_DISTANCE + STEPS / 2, STEPS), 2)

for dist in distances:
    mol_str = f"Li 0 0 0; H 0 0 {dist}"
    molecule = create_molecule(mol=mol_str, charge=CHARGE, basis=BASIS)
    nuclear_energy, one_body_mo_spin, two_body_mo_spin, energy_hf = (
        generate_molecule_data(molecule=molecule)
    )

    file_name = f"data/lih/lih_distance_{dist:.2f}"
    np.savez(
        file_name,
        distance=dist,
        nuclear_energy=nuclear_energy,
        one_body=one_body_mo_spin,
        two_body=two_body_mo_spin,
        energy_hartree_fock=energy_hf,
    )
    print(f"d = {dist:.2f} Å  E_HF = {energy_hf:.8f} Ha")
