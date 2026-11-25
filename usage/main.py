"""
Lanceur des quatre laboratoires
python main.py --lab i.
"""

import importlib.util
from pathlib import Path

from .utils import Options, parser

LABS = {
    "1": "1_jeu_de_donnees.py",
    "2": "2_encodage.py",
    "3": "3_classification.py",
    "4": "4_entrainement.py",
}


def charger_module(number):
    """Charger le module du laboratoire choisi."""
    path = Path(__file__).resolve().parent / LABS[number]
    spec = importlib.util.spec_from_file_location(f"laboratoire_{number}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main(argv=None):
    """Lancer le laboratoire choisi avec les options de la ligne de commande."""
    cli = parser("Lab de classification quantique")
    cli.add_argument("--lab", choices=[*LABS, "all"], default="all")
    args = vars(cli.parse_args(argv))
    selection = args.pop("lab")
    options = Options(**args)
    for number in LABS if selection == "all" else [selection]:
        print(f"\n=== Laboratoire {number} ===")
        try:
            charger_module(number).main(options)
        except NotImplementedError as exc:
            print(f"Exercice à compléter.")


if __name__ == "__main__":
    raise SystemExit(main())
