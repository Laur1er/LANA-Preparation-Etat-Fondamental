"""
state_preparation : préparation de l'état fondamental de molécules avec ADAPT-VQE.

Contenu du paquet :
    - ADAPT_VQE : la boucle ADAPT-VQE, commune à toutes les variantes;
    - CEOPool : pool du CEO-ADAPT-VQE (excitations de qubits couplées, OVP et MVP);
    - QEBPool : pool du QEB-ADAPT-VQE (excitations de qubits simples et doubles);
    - single_qubit_excitation_operator, double_qubit_excitation_operator :
      les opérateurs d'excitation de qubit T.

Sous-paquets : ceo, qeb, operators, hamiltonian et estimator_claude (simulateur exact).
"""

__version__ = "0.1"


from .operators.qubit_excitation import (
    single_qubit_excitation_operator,
    double_qubit_excitation_operator,
)

from .adapt_vqe import ADAPT_VQE
from .ceo.ceo_pool import CEOPool
from .qeb.qeb_pool import QEBPool
