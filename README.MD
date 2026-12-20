# LANA – Préparation d'état fondamental

Estimation de l'énergie de l'état fondamental de la molécule d'eau (H₂O) avec deux variantes de l'algorithme ADAPT-VQE : **CEO-ADAPT-VQE** et **QEB-ADAPT-VQE**. Les résultats sont comparés à la solution exacte (FCI).

## Contexte

Ce projet a été réalisé dans le cadre du cours **BSQ201** du baccalauréat en sciences de l'information quantique (BSIQ).

Les gaz à effet de serre jouent un grand rôle dans le réchauffement climatique, et la vapeur d'eau en fait partie. Pour simuler précisément de telles molécules, il faut connaître leur état fondamental. Ce calcul devient vite impossible sur un ordinateur classique quand la taille de la molécule augmente. Les algorithmes variationnels quantiques comme ADAPT-VQE construisent un circuit sur mesure pour approcher cet état sur un ordinateur quantique.

Nous calculons la **courbe de dissociation de H₂O** : les deux liaisons O-H sont étirées symétriquement de 0.5 Å à 3.0 Å, et pour chaque distance nous comparons l'énergie obtenue, le nombre d'itérations, de paramètres et de portes CNOT des deux méthodes.

### CEO-ADAPT-VQE en bref

ADAPT-VQE construit son ansatz une itération à la fois : à chaque étape, il ajoute l'opérateur du *pool* qui a le plus grand gradient d'énergie, puis il réoptimise tous les paramètres avec un VQE. Le pool QEB (*qubit-excitation-based*) contient des excitations simples et doubles de qubits. Le pool CEO (*coupled exchange operators*) regroupe les excitations qui agissent sur les mêmes qubits en un seul bloc, implémenté par un circuit plus économe en CNOT. On obtient ainsi des circuits moins profonds pour la même précision.

- Article original CEO-ADAPT-VQE : M. Ramôa *et al.*, « Reducing the Resources Required by ADAPT-VQE Using Coupled Exchange Operators and Improved Subroutines », *npj Quantum Information* **11**, 86 (2025). [arXiv:2407.08696](https://arxiv.org/abs/2407.08696)
- QEB-ADAPT-VQE : Y. S. Yordanov *et al.*, *Communications Physics* **4**, 228 (2021). [arXiv:2011.10540](https://arxiv.org/abs/2011.10540)

## Auteurs

- Laurier Perron
- Nathan Gingras
- Anthony Dubeau
- Amarey Hajouji Idrissi Rios

## Organisation du dépôt

Le code général (qui ne dépend pas de la molécule) se trouve dans le package `state_preparation`. Le dossier `usage` contient les scripts propres à notre étude de H₂O et sert d'exemple d'utilisation du package.

```
LANA-Preparation-Etat-Fondamental/
├── state_preparation/            # Package principal
│   ├── adapt_vqe.py              # Boucle ADAPT : sélection des opérateurs selon le gradient (classe ADAPT_VQE)
│   ├── vqe_solver.py             # Optimisation VQE des paramètres et métriques du circuit (CNOT, profondeur, ...)
│   ├── base_pool.py              # Classe abstraite commune aux pools d'opérateurs (CEO et QEB)
│   ├── utils.py                  # Outils : paramètres variationnels, etc.
│   ├── ceo/                      # Pool CEO (coupled exchange operators)
│   │   ├── base_block.py         # Classe abstraite d'un bloc d'excitations agissant sur les mêmes qubits
│   │   ├── single.py             # Bloc d'excitations simples (un électron change d'état)
│   │   ├── double_same_spin.py   # Bloc d'excitations doubles, spins identiques
│   │   ├── double_diff_spin.py   # Bloc d'excitations doubles, spins différents
│   │   ├── ceo_gates.py          # Circuits des opérateurs CEO, optimisés pour réduire les CNOT
│   │   └── ceo_pool.py           # Construction du pool CEO à partir des blocs
│   ├── qeb/                      # Pool QEB (qubit-excitation-based), pour comparer avec CEO
│   │   ├── qeb_gates.py          # Circuits des excitations QEB
│   │   └── qeb_pool.py           # Construction du pool QEB
│   ├── hamiltonian/
│   │   ├── mapping.py            # Opérateurs d'annihilation fermioniques (Jordan-Wigner)
│   │   └── hamiltonian.py        # Construction de l'hamiltonien qubit à partir des intégrales h_pq et h_pqrs
│   ├── operators/
│   │   ├── qubit_annihilation.py # Opérateurs d'annihilation de qubits Q = (X + iY)/2
│   │   └── qubit_excitation.py   # Opérateurs d'excitation de qubits
│   └── estimator/
│       └── simulator.py          # Simulateur exact, pour vérifier les résultats obtenus
├── usage/                        # Scripts d'expérience sur H₂O
│   ├── config.json               # Constantes : chemins, paramètres ADAPT, molécule, styles des figures
│   ├── utils.py                  # Outils communs : config, parser, chargement des données, hamiltonien, CSV
│   ├── generate_h2o_data.py      # Génère les intégrales moléculaires (.npz) avec PySCF
│   ├── adapt_h2o.py              # Roule CEO- et QEB-ADAPT-VQE pour chaque distance O-H
│   ├── analyse_h2o.py            # Trace la courbe de dissociation
│   └── analyse_iteration.py      # Comparaison CEO vs QEB itération par itération
├── tests/                        # Tests unitaires (pytest)
├── data/
│   └── h2o_frozen/               # Données H₂O (O 1s et doublet libre gelés, 10 qubits), 0.50 à 3.00 Å
├── results/
│   ├── h2o_frozen/               # Résultats CSV par distance (CEO et QEB)
│   ├── iterations/               # Résultats et figure de l'analyse par itération
│   └── figure/                   # Courbe de dissociation
├── rapport/                      # Rapport scientifique (LaTeX + rapport.pdf)
├── rapport_gei/                  # Cahier de génie logiciel (LaTeX)
├── tutoriel.ipynb                # Tutoriel Jupyter : exemple complet sur H₂O
├── presentation.pdf              # Présentation du projet
├── pyproject.toml
└── requirements.txt
```

### Architecture

`ADAPT_VQE` (dans `adapt_vqe.py`) reçoit un hamiltonien qubit, le nombre d'électrons et une classe de pool. Il n'utilise que l'interface `BasePool`, ce qui lui permet de rouler aussi bien `CEOPool` que `QEBPool`. À chaque itération, il choisit l'opérateur au plus grand gradient, puis il appelle `vqe_solver` pour réoptimiser les paramètres et produire le résultat (énergie, paramètres, nombre de CNOT, profondeur du circuit, ...). Dans `ceo/`, les classes `single`, `double_same_spin` et `double_diff_spin` sont les implémentations concrètes de `base_block`.

Exemple minimal :

```python
from state_preparation import ADAPT_VQE, CEOPool
from state_preparation.hamiltonian import (
    build_qubit_hamiltonian,
    annihilation_operators_with_jordan_wigner,
)

annihilation_ops = annihilation_operators_with_jordan_wigner(one_body.shape[0])
creation_ops = [op.adjoint() for op in annihilation_ops]
hamiltonian = build_qubit_hamiltonian(one_body, two_body, annihilation_ops, creation_ops)

result = ADAPT_VQE(hamiltonian, n_electrons, CEOPool, max_iter=25).run()
print(result.energy, result.n_cnot)
```

## Prérequis

- Python 3.12 ou plus récent (exigé par numpy et scipy ; testé avec Python 3.13)
- pip
- Git

Les dépendances sont déclarées dans `pyproject.toml`. `requirements.txt` fixe les versions exactes avec lesquelles le projet a été testé :

| Package    | Version |
|------------|---------|
| qiskit     | 2.6.1   |
| numpy      | 2.5.4   |
| scipy      | 1.18.1  |
| matplotlib | 3.11.2  |
| pylatexenc | 2.11    |
| pytest     | 9.1.1   |
| flit       | 4.1.0   |

Dépendance optionnelle : [PySCF](https://pyscf.org/), seulement pour régénérer les données moléculaires (`generate_h2o_data.py`). PySCF n'est pas supporté nativement sous Windows : utilisez Linux, macOS ou WSL. Les données déjà générées sont incluses dans `data/`.

## Installation

```bash
git clone https://github.com/Laur1er/LANA-Preparation-Etat-Fondamental.git
cd LANA-Preparation-Etat-Fondamental
```

Créer et activer un environnement virtuel :

```bash
python -m venv .venv
# Windows (PowerShell)
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate
```

Installer le package `state_preparation` en mode éditable, avec ses dépendances et pytest :

```bash
pip install -e ".[dev]"
```

Pour reproduire exactement l'environnement testé, installer d'abord les versions fixées : `pip install -r requirements.txt`.

(Optionnel) Pour régénérer les données moléculaires (Linux, macOS ou WSL) :

```bash
pip install -e ".[data]"
```

## Exécution

Toutes les commandes se lancent **depuis la racine du dépôt**, avec `python -m`. Chaque script accepte l'option `--help`, et `--input` / `--output` pour changer de dossier.

Les valeurs par défaut (dossiers, distances, nombre d'itérations, seuils, couleurs des figures) sont réunies dans [`usage/config.json`](usage/config.json) : modifiez ce fichier plutôt que les scripts.

### 1. Générer les données moléculaires (optionnel, PySCF requis)

```bash
python -m usage.generate_h2o_data --freeze-lone-pair
```

`--freeze-lone-pair` gèle aussi le doublet libre de l'oxygène (10 qubits au lieu de 12) : c'est le réglage utilisé pour les données de `data/h2o_frozen/`. Autres options : `--start 0.5 --stop 3.0 --step 0.1` (distances O-H en Å), `--basis sto-3g`, `--no-frozen-core`.

### 2. Rouler CEO- et QEB-ADAPT-VQE sur la courbe de dissociation

```bash
python -m usage.adapt_h2o
```

Le script lit `data/h2o_frozen/` et produit un fichier `result_h2o_<distance>.csv` par distance dans `results/h2o_frozen/`. `--begin N` reprend le calcul à partir du N-ième fichier.

### 3. Tracer la courbe de dissociation

```bash
python -m usage.analyse_h2o
```

### 4. Comparer CEO et QEB itération par itération

```bash
python -m usage.analyse_iteration
```

Options : `--distance 1.0` (par défaut, la distance qui minimise l'énergie FCI), `--threshold 1e-6`, `--max-iter 100`, et `--plot-only` pour retracer la figure à partir des CSV existants sans refaire le calcul.

### Tutoriel Jupyter

Le cahier [`tutoriel.ipynb`](tutoriel.ipynb) présente un exemple complet (H₂O à 1.0 Å), avec les entrées, les étapes et l'interprétation des sorties. Il fonctionne sans PySCF : il charge alors les données précalculées. Ouvrez-le depuis la racine du dépôt :

```bash
pip install -e ".[notebook]"
jupyter notebook tutoriel.ipynb
```

### Tests

```bash
pytest
```

## Résultats

![Courbe de dissociation de H₂O](results/figure/dissociation_h2o.png)

L'analyse complète se trouve dans le [rapport](rapport/rapport.pdf) et dans la [présentation](presentation.pdf).
