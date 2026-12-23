#ce programme est un estimateur quantique de la structure de molécules selon la méthode de CEO-ADAPT-VQE, qeb_ADAPT_VQE et un simulation exacte. 

il a été réaliser dans le cadre de notre cours projets intégrateur en solutionquantique (BSQ201) 

présentation de base de l'algorithne:
CEO-ADAPT-VQE est un algoritme quantique destiner a trouver le minimum énergétique de sytème donner. 
il est baser sur ADAPT-VQE et tente de supprimmer le porte z des créateur d'annilation et de création quantique afin de minimiser le nombre de Cnot. 

Organisation:

La majoriter du programme qui n'est pas hard coded pour notre molécule est dans state_preparation. vous pouver donc consider usage comme un exemple d'utilisation

state_preparation:

CEO
 -init : explication sur la classe.
 -base_block : classe abstraite qui permet l'utilisation de double_diff_spin, double_same_spin et single.
 -ceo_gates : sourtout des mathématique lourde qui sont difficile a prouver mais qui regroupe les opérateur pour minimiser les Cnot.
 -ceo_pool : construit les blocks du pool avec des opérateur d'exitation et regrouper ceux qui ont le même support
 -double_diff_spin : un block qui contient les opérateurs d'exitation qui on des spins différent
 -double_same_spin : un block qui contient les opérateurs d'exitation qui on des spins identique
 -single : un block qui contient les opérateurs d'exitation qui n'ont qu'un élecrons qui change d'états.

estimation_claude
 -init : explication sur la classe
 -simulateur : fait un simulation exacte pour tester les résultats optenue si nécéssaire 

hamiltonien
 -init : explication de la classe
 -hamiltonien : convertit les hamiltonien fermionique en hamiltonien qubit avec des ses opérateur de creation et annilation.  (en gros en changement de base)
 -mapping : construit les oppérateur d'annihilation ferminique

opérateur
 -init : explication vague
 -qubit_annihilation : construit les opérateur annilation qui on peut de Z
 -qubit_exitaion : construit les opérateur d'exitation

qeb:    (pour comparer avec CEO)
 -init : explication
 -qeb_gates : créer les gates attendue pour qeb
 -qeb_pool : créer le pool d'opérateur de qeb

-init: explication
-adapt_vqe : gère la partie ADAPT de l'algorithme choisie (CEO ou qeb)
-base_pool : classe abstract qui permet d'utiliser les pool des deux algorithme
-utils : créer les paramètre qui sont varier pendant l'éxécution
-vqe_solver : gère la partie vqe de l'algorithme choisie et retourne le résultat

#les requirements:
python: version minimal ???
pip: version minimal ???
Git: version minimal ???
flit==4.1.0
numpy==2.5.4
pytest==9.1.1
qiskit==2.6.1
scipy==1.18.1
matplotlib==3.11.2
pylatexenc==2.11

#installation:
git clone <https://github.com/Laur1er/LANA-Preparation-Etat-Fondamental.git>
cd LANA-Preparation-Etat-Fondamental

créer environement virtuelle et l'activer:
python -m venv .venv
.venv\Scripts\activate

installer les requirements:
pip install -r requirements.txt

Autheur:
Anthony Dubeau
Laurier Perron
Amarey Hir
Nathan Gingras

quand j'ai fait pip install:
certifi            2026.10.23
charset-normalizer 3.5.2
colorama           0.4.6
contourpy          1.4.0
cycler             0.12.1
dill               0.4.1
docutils           0.23
flit               4.1.0
flit_core          4.2.0
fonttools          4.69.1
idna               3.20
iniconfig          2.3.1
kiwisolver         1.5.1
matplotlib         3.11.2
numpy              2.5.4
packaging          26.3
pillow             13.0.0
pip                26.2.1
pluggy             1.7.0
Pygments           2.21.0
pylatexenc         2.11
pyparsing          3.3.3
pytest             9.1.1
python-dateutil    4.0.0
qiskit             2.6.1
requests           2.34.2
rustworkx          0.18.1
scipy              1.18.1
stevedore          5.9.1
tomli_w            1.2.0
tqdm               4.70.1
typing_extensions  4.16.0
tzdata             2026.6
urllib3            2.8.0