"""
CEO-ADAPT-VQE : pool d'excitations de qubits couplées (CEO).

Les opérateurs sont regroupés en blocs par support (sous-ensemble de spin-orbitales) :
    - SingleExcitationSupportBlock : excitation simple (2 spin-orbitales de même spin);
    - DoubleExcitationDifferentSpinSupportBlock : excitations doubles sur 2 up et 2 down;
    - DoubleExcitationSameSpinSupportBlock : excitations doubles sur 4 spin-orbitales de même spin.
CEOPool assemble ces blocs; ceo_gates contient les circuits OVP (9 CNOT) et MVP (13 CNOT).
"""

from .base_block import BaseSupportBlock
from .double_same_spin import DoubleExcitationSameSpinSupportBlock
from .double_diff_spin import DoubleExcitationDifferentSpinSupportBlock
from .single import SingleExcitationSupportBlock

from .ceo_pool import CEOPool
