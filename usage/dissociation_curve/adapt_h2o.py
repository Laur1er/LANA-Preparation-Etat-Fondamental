"""
Calcul du paysage énergétique de la molécule d'eau avec CEO-ADAPT-VQE et QEB-ADAPT-VQE,
lorsque ses liaisons O-H sont étirées symétriquement.
"""

import numpy as np

import argparse
import csv
from tqdm import tqdm
from pathlib import Path

from state_preparation import ADAPT_VQE, CEOPool, QEBPool
from state_preparation.hamiltonian import (
    build_qubit_hamiltonian,
    annihilation_operators_with_jordan_wigner,
)


def load_h2o_data(folder: Path) -> list:
    """Charge tous les fichiers .npz du dossier, triés par distance O-H."""
    data = []
    for filename in folder.glob("h2o_distance_*.npz"):
        with np.load(filename) as file:
            data.append({key: file[key] for key in file.files})
    data.sort(key=lambda d: float(d["distance"]))
    return data


#  Programme principal
def parse_arguments() -> argparse.Namespace:
    """Lit les arguments de la ligne de commande (dossiers d'entrée et de sortie)."""
    parser = argparse.ArgumentParser(
        description="Génère les données de H2O pour une élongation symétrique O-H."
    )
    parser.add_argument(
        "--input", type=Path, default=Path("data/h2o"), help="Dossier des données"
    )
    parser.add_argument(
        "--output", type=Path, default=Path("results/h2o"), help="Dossier de sortie"
    )
    parser.add_argument(
        "--begin",
        type=int,
        default=1,
        help="Numero de fichier de départ.",
    )
    return parser.parse_args()


def main() -> None:
    """Roule CEO- et QEB-ADAPT-VQE pour chaque distance O-H et sauvegarde les résultats."""
    args = parse_arguments()
    args.output.mkdir(parents=True, exist_ok=True)
    configs = load_h2o_data(args.input)

    # Pour chaque configurations, on cherche a faire un/des ADAPT-VQE puis sortir les données comme le nombre de CNOT, Profondeur du circuit.
    for config in tqdm(configs[args.begin - 1 :], f"Configuration"):

        # Prendre les données
        distance = float(config["distance"])
        e_constant = float(config["constant_energy"])
        one_body = np.array(config["one_body"])
        two_body = np.array(config["two_body"])
        n_electrons = int(config["n_electrons"])
        e_hf = float(config["energy_hartree_fock"])
        e_fci = float(config["energy_fci"])

        # Construction du hamiltonien
        num_states = one_body.shape[0]
        annilation_ops = annihilation_operators_with_jordan_wigner(num_states)
        creation_ops = [annilation_op.adjoint() for annilation_op in annilation_ops]
        hamiltonian = build_qubit_hamiltonian(
            one_body, two_body, annilation_ops, creation_ops
        )

        # Rouler le CEO-ADAPT-VQE
        ceo_adapt_vqe = ADAPT_VQE(hamiltonian, n_electrons, CEOPool, max_iter=25)
        qeb_adapt_vqe = ADAPT_VQE(hamiltonian, n_electrons, QEBPool, max_iter=25)

        res_ceo = ceo_adapt_vqe.run()
        res_qeb = qeb_adapt_vqe.run()

        # Sauvegarde en CSV : une ligne par pool (CEO, QEB).
        rows = [
            {
                "distance": distance,
                "pool": pool,
                "energy": res.energy,
                "energy_total": res.energy + e_constant,
                "energy_hartree_fock": e_hf,
                "energy_fci": e_fci,
                "error_fci": res.energy + e_constant - e_fci,
                "converged": res.converged,
                "threshold": res.threshold,
                "num_iteration": res.num_iteration,
                "num_params": res.num_params,
                "num_paulis_to_mes": res.num_paulis_to_mes,
                "circuit_depth": res.circuit_depth,
                "n_gates": res.n_gates,
                "n_cnot": res.n_cnot,
                "parameters": res.parameters,
                "energy_history": res.energy_history,
            }
            for pool, res in [("CEO", res_ceo), ("QEB", res_qeb)]
        ]
        with open(
            args.output / f"result_h2o_{distance:.2f}.csv",
            "w",
            newline="",
            encoding="utf-8",
        ) as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
