from typing import List

import numpy as np
from qiskit.quantum_info import PauliList, SparsePauliOp


def annihilation_operators_with_jordan_wigner(num_states: int) -> List[SparsePauliOp]:
    """
    Builds the annihilation operators as sum of two Pauli Strings for given number of fermionic states using the Jordan Wigner mapping.
    Taken from BSQ101 VQE project.

    Args:
        num_states (int): Number of fermionic states.

    Returns:
        List[SparsePauliOp]: The annihilation operators
    """

    z_bits_1 = np.tril(np.ones((num_states, num_states)), -1)
    x_bits_1 = np.identity(num_states)
    z_bits_2 = np.tril(np.ones((num_states, num_states)), 0)
    x_bits_2 = np.identity(num_states)

    paulis1 = PauliList.from_symplectic(z_bits_1, x_bits_1)
    paulis2 = PauliList.from_symplectic(z_bits_2, x_bits_2)

    annihilation_operators = [
        SparsePauliOp(data=(paulis1[i], paulis2[i]), coeffs=(0.5, 0.5j))
        for i in range(num_states)
    ]

    return annihilation_operators
