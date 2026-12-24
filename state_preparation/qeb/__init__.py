"""
QEB-ADAPT-VQE : pool d'excitations de qubits simples et doubles.

    - QEBPool : le pool, qui ajoute une excitation à la fois à l'ansatz;
    - qeb_gates : circuits minimaux en CNOT (2 pour une simple, 13 pour une double).
"""

from .qeb_pool import QEBPool
