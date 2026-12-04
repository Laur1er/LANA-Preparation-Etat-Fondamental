"""
Analyse itération par itération de CEO-ADAPT-VQE et QEB-ADAPT-VQE pour la molécule
d'eau, à une seule distance O-H (par défaut celle qui minimise l'énergie FCI), avec
un critère d'arrêt très petit afin de comparer les deux algorithmes.

Produit un CSV par pool (une ligne par itération) et une figure de comparaison.
"""

import argparse
import csv
from dataclasses import asdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from state_preparation import ADAPT_VQE, CEOPool, QEBPool
from state_preparation.hamiltonian import (
    build_qubit_hamiltonian,
    annihilation_operators_with_jordan_wigner,
)

CHEMICAL_ACCURACY = 1.6e-3  # Précision chimique, 1 kcal/mol (Ha)

POOLS = {"CEO": CEOPool, "QEB": QEBPool}

# Couleur et marqueur fixes pour chaque pool (mêmes que analyse_h20.py)
POOL_STYLES = {
    "CEO": {"color": "#257de0", "marker": "o"},
    "QEB": {"color": "#f47230", "marker": "s"},
}


#  Chargement des données
def load_config(folder: Path, distance: float | None) -> dict:
    """
    Charge le fichier .npz de la distance demandée. Si distance est None, prend
    celui dont l'énergie FCI est minimale (géométrie d'équilibre).
    """
    configs = []
    for file in folder.glob("h2o_distance_*.npz"):
        with np.load(file) as z:
            configs.append({key: z[key] for key in z.files})
    if not configs:
        raise FileNotFoundError(f"Aucun fichier h2o_distance_*.npz dans {folder}")

    if distance is None:
        return min(configs, key=lambda c: float(c["energy_fci"]))

    for config in configs:
        if np.isclose(float(config["distance"]), distance):
            return config
    raise ValueError(f"Aucune donnée à la distance {distance} Å dans {folder}")


def build_hamiltonian(config: dict):
    """Construit l'hamiltonien qubit (Jordan-Wigner) de la configuration."""
    one_body = np.array(config["one_body"])
    two_body = np.array(config["two_body"])
    annihilation_ops = annihilation_operators_with_jordan_wigner(one_body.shape[0])
    creation_ops = [op.adjoint() for op in annihilation_ops]
    return build_qubit_hamiltonian(one_body, two_body, annihilation_ops, creation_ops)


def csv_path(output: Path, distance: float, pool: str) -> Path:
    """Chemin du CSV des itérations d'un pool."""
    return output / f"iterations_h2o_{distance:.2f}_{pool}.csv"


#  Calcul
def run_adapt_vqe(config: dict, output: Path, threshold: float, max_iter: int) -> None:
    """Roule ADAPT-VQE avec chaque pool et écrit un CSV par pool (une ligne par itération)."""
    distance = float(config["distance"])
    e_constant = float(config["constant_energy"])
    e_fci = float(config["energy_fci"])
    hamiltonian = build_hamiltonian(config)
    n_electrons = int(config["n_electrons"])

    output.mkdir(parents=True, exist_ok=True)
    for pool, pool_class in POOLS.items():
        print(f"\n{pool}-ADAPT-VQE à {distance:.2f} Å")
        result = ADAPT_VQE(
            hamiltonian, n_electrons, pool_class, max_iter=max_iter, threshold=threshold
        ).run()

        rows = []
        for stats in result.iterations:
            row = {"pool": pool, "distance": distance, **asdict(stats)}
            row["energy_total"] = stats.energy + e_constant
            row["error_fci"] = stats.energy + e_constant - e_fci
            row["converged"] = result.converged
            row["threshold"] = threshold
            rows.append(row)

        with open(
            csv_path(output, distance, pool), "w", newline="", encoding="utf-8"
        ) as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)


def read_iterations(output: Path, distance: float) -> dict[str, list[dict]]:
    """Relit les CSV des itérations : {pool: [ligne, ...]} avec les nombres convertis."""
    data = {}
    for pool in POOLS:
        path = csv_path(output, distance, pool)
        if not path.exists():
            continue
        with open(path, newline="", encoding="utf-8") as f:
            rows = []
            for row in csv.DictReader(f):
                rows.append(
                    {
                        key: (
                            value == "True"
                            if key == "converged"
                            else value if key == "pool" else float(value)
                        )
                        for key, value in row.items()
                    }
                )
        data[pool] = rows
    if not data:
        raise FileNotFoundError(
            f"Aucun CSV d'itérations à {distance:.2f} Å dans {output}"
        )
    return data


#  Analyse
def print_summary(data: dict[str, list[dict]]) -> None:
    """Affiche un résumé par pool, dont la première itération sous la précision chimique."""
    print()
    for pool, rows in data.items():
        last = rows[-1]
        print(
            f"{pool} : convergé={last['converged']}, itérations={int(last['iteration'])}, "
            f"paramètres={int(last['num_params'])}, CNOT={int(last['n_cnot'])}, "
            f"|erreur FCI|={abs(last['error_fci']):.2e} Ha, "
            f"norme du gradient={last['gradient_norm']:.2e}"
        )
        reached = next(
            (r for r in rows if abs(r["error_fci"]) < CHEMICAL_ACCURACY), None
        )
        if reached is None:
            print("    précision chimique jamais atteinte")
        else:
            print(
                f"    précision chimique atteinte à l'itération {int(reached['iteration'])} "
                f"({int(reached['n_cnot'])} CNOT, {int(reached['num_params'])} paramètres)"
            )


def plot_iterations(data: dict[str, list[dict]], config: dict, output: Path) -> Path:
    """
    Figure 1x3, selon l'itération : erreur par rapport au FCI avec la précision
    chimique (gauche), nombre total de CNOT (milieu) et nombre de paramètres (droite).
    """
    distance = float(config["distance"])
    fig, (ax_err, ax_cnot, ax_params) = plt.subplots(
        1, 3, figsize=(15, 4.8), sharex=True
    )

    for pool, rows in data.items():
        style = POOL_STYLES.get(pool, {"color": None, "marker": "^"})
        kwargs = dict(
            color=style["color"],
            marker=style["marker"],
            markersize=4,
            lw=1.5,
            label=pool,
        )
        iteration = [r["iteration"] for r in rows]

        ax_err.semilogy(
            iteration, [max(abs(r["error_fci"]), 1e-12) for r in rows], **kwargs
        )
        ax_cnot.plot(iteration, [r["n_cnot"] for r in rows], **kwargs)
        ax_params.plot(iteration, [r["num_params"] for r in rows], **kwargs)

    ax_err.axhline(
        CHEMICAL_ACCURACY, color="#666666", ls=":", lw=1.2, label="Précision chimique"
    )

    ax_err.set_ylabel("|E − E$_{FCI}$| (Ha)")
    ax_cnot.set_ylabel("Nombre de CNOT")
    ax_params.set_ylabel("Nombre de paramètres")

    ax_err.set_title("Erreur selon l'itération")
    ax_cnot.set_title("Taille du circuit")
    ax_params.set_title("Nombre de paramètres")

    for ax in (ax_err, ax_cnot, ax_params):
        ax.set_xlabel("Itération ADAPT")
        ax.grid(True, color="#e5e5e5", lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False)

    fig.suptitle(f"ADAPT-VQE pour H$_2$O à {distance:.2f} Å : CEO et QEB")
    fig.tight_layout()

    output.mkdir(parents=True, exist_ok=True)
    path = output / f"iterations_h2o_{distance:.2f}.png"
    fig.savefig(path, dpi=300)
    plt.close(fig)
    return path


#  Programme principal
def parse_arguments() -> argparse.Namespace:
    """Lit les arguments de la ligne de commande."""
    parser = argparse.ArgumentParser(
        description="Compare CEO- et QEB-ADAPT-VQE itération par itération pour H2O."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/h2o_frozen"),
        help="Dossier des données",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/iterations"),
        help="Dossier de sortie",
    )
    parser.add_argument(
        "--distance",
        type=float,
        default=None,
        help="Distance O-H (Å). Par défaut : celle qui minimise l'énergie FCI.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=1e-6,
        help="Seuil sur la norme des gradients.",
    )
    parser.add_argument(
        "--max-iter", type=int, default=100, help="Nombre maximal d'itérations ADAPT."
    )
    parser.add_argument(
        "--plot-only",
        action="store_true",
        help="Relit les CSV existants sans refaire le calcul.",
    )
    return parser.parse_args()


def main() -> None:
    """Roule l'expérience (sauf avec --plot-only), puis affiche le résumé et trace la figure."""
    args = parse_arguments()
    config = load_config(args.input, args.distance)
    distance = float(config["distance"])

    if not args.plot_only:
        run_adapt_vqe(config, args.output, args.threshold, args.max_iter)

    data = read_iterations(args.output, distance)
    print_summary(data)
    path = plot_iterations(data, config, args.output)
    print(f"\nFigure enregistrée : {path}")


if __name__ == "__main__":
    main()
