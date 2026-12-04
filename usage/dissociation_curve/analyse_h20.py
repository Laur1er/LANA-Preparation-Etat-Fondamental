import matplotlib.pyplot as plt
from pathlib import Path
import argparse

import csv


#  Programme principal
def parse_arguments() -> argparse.Namespace:
    """Lit les arguments de la ligne de commande (dossiers d'entrée et de sortie)."""
    parser = argparse.ArgumentParser(
        description="Génère les données de H2O pour une élongation symétrique O-H."
    )
    parser.add_argument(
        "--input", type=Path, default=Path("results/h2o"), help="Dossier des données"
    )
    parser.add_argument(
        "--output", type=Path, default=Path("results/figure"), help="Dossier de sortie"
    )
    parser.add_argument(
        "--begin",
        type=int,
        default=1,
        help="Numero de fichier de départ.",
    )
    return parser.parse_args()


# Couleur et marqueur fixes pour chaque pool
POOL_STYLES = {
    "CEO": {"color": "#257de0", "marker": "o", "size": 5},
    "QEB": {"color": "#f47230", "marker": "s", "size": 9},
}


def read_results(input_dir: Path, begin: int) -> list[dict]:
    """Lit les fichiers result_*.csv du dossier, à partir du fichier numéro `begin` (1 = premier)."""
    files = sorted(input_dir.glob("result_*.csv"))

    rows = []
    for filename in files[begin - 1 :]:
        with open(filename, newline="", encoding="utf-8") as file:
            for row in csv.DictReader(file):
                rows.append(
                    {
                        "distance": float(row["distance"]),
                        "pool": row["pool"],
                        "energy_total": float(row["energy_total"]),
                        "energy_hartree_fock": float(row["energy_hartree_fock"]),
                        "energy_fci": float(row["energy_fci"]),
                        "error_fci": float(row["error_fci"]),
                    }
                )
    return rows


def plot_dissociation(rows: list[dict], output_dir: Path) -> Path:
    """Trace la courbe de dissociation : HF, FCI et ADAPT-VQE pour chaque pool."""
    # Références HF et FCI : une valeur par distance
    references = {r["distance"]: r for r in rows}
    distances = sorted(references)
    energy_hf = [references[distance]["energy_hartree_fock"] for distance in distances]
    energy_fci = [references[distance]["energy_fci"] for distance in distances]

    fig, ax_energy = plt.subplots(figsize=(7, 4.5))

    ax_energy.plot(
        distances, energy_hf, "--", color="#666666", lw=1.5, label="Hartree-Fock"
    )
    ax_energy.plot(distances, energy_fci, "-", color="#191919", lw=1.5, label="FCI")

    pools = sorted({r["pool"] for r in rows})
    for pool in pools:
        pool_rows = sorted(
            (r for r in rows if r["pool"] == pool), key=lambda r: r["distance"]
        )
        x = [r["distance"] for r in pool_rows]
        style = POOL_STYLES.get(pool, {"color": None, "marker": "^", "size": 7})
        ax_energy.plot(
            x,
            [r["energy_total"] for r in pool_rows],
            linestyle="none",
            marker=style["marker"],
            markersize=style["size"],
            markerfacecolor="none" if style["size"] > 6 else style["color"],
            markeredgecolor=style["color"],
            markeredgewidth=1.5,
            zorder=3 if style["size"] <= 6 else 2,
            label=f"ADAPT-VQE ({pool})",
        )

    ax_energy.set_ylabel("Énergie totale (Ha)")
    ax_energy.set_title("Courbe de dissociation de H$_2$O (élongation symétrique O–H)")
    ax_energy.set_xlabel("Distance O–H (Å)")
    ax_energy.legend(frameon=False)
    ax_energy.grid(True, color="#e5e5e5", lw=0.8)
    ax_energy.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "dissociation_h2o.png"
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    return output_path


def main():
    args = parse_arguments()
    rows = read_results(args.input, args.begin)
    output_path = plot_dissociation(rows, args.output)
    print(f"Figure enregistrée : {output_path}")


if __name__ == "__main__":
    main()
