
from qiskit import QuantumCircuit
import qiskit
from qiskit.quantum_info import SparsePauliOp

class QUEPool():

    operators: list[SparsePauliOp]

    def improve_ansatz(ansatz,energy_gradients):
        max = energy_gradients[0]
        max_index = 0
        for i in range(1,len(energy_gradients)):
            if abs(energy_gradients[i]) > max:
                max = energy_gradients[i]
                max_index = i

        ansatz.append(qiskit.quantum_info.operators.exponentials.exponential(QUEPool.operators[max_index], energy_gradients[max_index]), ansatz.qubits)
        #pas sur si c'est la bonne chose.

        #ansatz.exp(energy_gradients[max_index])
        #energy_gradients
        #qiskit.quantum_info.polyexponetial()
        #qiskit.quantum_info.exponetial()

            