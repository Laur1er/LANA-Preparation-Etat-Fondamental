"""
Calcul du paysage énergétique de la molécule d'eau avec CEO-ADAPT-VQE et QEB-ADAPT-VQE,
lorsque ses liaisons O-H sont étirées symétriquement.

Produit un CSV par distance O-H (une ligne par pool).

Utilisation (depuis la racine du dépôt) :
    python -m usage.adapt_h2o
    python -m usage.adapt_h2o --begin 5
"""

import argparse

from state_preparation import ADAPT_VQE
from usage.utils import CONFIG, POOLS, build_hamiltonian, load_h2o_data, make_parser, write_csv


#  Programme principal
def parse_arguments() -> argparse.Namespace:
    """Lit les arguments de la ligne de commande."""
    parser = make_parser(
        "Roule CEO- et QEB-ADAPT-VQE pour chaque distance O-H de H2O.",
        input_default=CONFIG["paths"]["data"],
        output_default=CONFIG["paths"]["results"],
        begin=True,
    )
    return parser.parse_args()


def main() -> None:
    """Roule CEO- et QEB-ADAPT-VQE pour chaque distance O-H et sauvegarde les résultats."""
    args = parse_arguments()
    adapt_params = CONFIG["adapt"]["dissociation"]
    configs = load_h2o_data(args.input)

    # Pour chaque configuration : un ADAPT-VQE par pool, puis sauvegarde des métriques (CNOT, profondeur, ...)
    for config in configs[args.begin - 1 :]:
        distance = float(config["distance"])
        e_constant = float(config["constant_energy"])
        e_fci = float(config["energy_fci"])
        print(f"Distance O-H : {distance:.2f} Å")

        hamiltonian = build_hamiltonian(config)
        n_electrons = int(config["n_electrons"])

        rows = []
        for pool, pool_class in POOLS.items():
            res = ADAPT_VQE(hamiltonian, n_electrons, pool_class, **adapt_params).run()
            rows.append(
                {
                    "distance": distance,
                    "pool": pool,
                    "energy": res.energy,
                    "energy_total": res.energy + e_constant,
                    "energy_hartree_fock": float(config["energy_hartree_fock"]),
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
            )

        write_csv(args.output / f"result_h2o_{distance:.2f}.csv", rows)


if __name__ == "__main__":
    main()
