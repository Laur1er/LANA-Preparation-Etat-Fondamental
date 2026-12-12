<!--
C'est un bon premier jet! J'aime particulièrement ta partie sur l'installation.

Voici quelques trucs que j'améliorerais ou ajouterais:
    1- Formattage (ex: mettre des titres sur tes sections découpées avec #)
    2- Schéma de la structure sous forme d'arbre
    3- Raison du projet (BSQ201)
    4- Auteurs
    5- Mini présentation de CEO-ADAPT avec un lien sur l'article original.  
-->

ce programme est un estimateur quantique de la structure de molécules selon la méthode de CEO-ADAPT-VQE, qeb_ADAPT_VQE et un simulation exacte. 

le programme est organiser de manière suivante:
La majoriter du programme qui n'est pas hard coded pour notre molécule est dans state_preparation.
les fichiers adapt_vqe exécute les parties adapt de l'algorithme en utilisant base_pool comme interface pour pouvoir gérer plusieur algorithme de type ADAPT. vqe_solver execute la partie de vqe et génèrent les résultats. 

Les dossiés qeb et ceo impémente les méthode de base_pool pour leur alogorithme spécifique.
hamiltonian utilise des opérateurs fermioniques pour créer l'hamiltonian.
Le dossier operators créer les opérateur d'exitation des qubits.
Estimator_claude est simulateur exacte pour vérifier nos valeur opteneue. 

Pour le dossier ceo les gate et pool sont générer a partir du fichier base_block qui regroupent les opérateur qui agicent sur la même base. ce sont les fichiés double_diff_spin, double_same_spin et single sont des les méthode concret de base_block


les fichier adapt_h2o montre notre exemple de sur la molécule d'eau.


les requirements:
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

installation:
git clone <https://github.com/Laur1er/LANA-Preparation-Etat-Fondamental.git>
cd LANA-Preparation-Etat-Fondamental

créer environement virtuelle et l'activer:
python -m venv .venv
.venv\Scripts\activate

installer les requirements:
pip install -r requirements.txt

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