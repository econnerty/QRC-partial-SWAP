# Authors: Erik Connerty and Ethan Evans

import numpy as np
import qiskit as qs
from qiskit.circuit.library import UnitaryGate
from qiskit.circuit.library.standard_gates import CXGate
from qiskit.circuit.library import SwapGate
import scipy.stats


# def controlled_X(leak_rate):
#     D = np.diag([1, np.exp(1j * np.pi * leak_rate)])
#     H = np.array([[1, 1], [1, -1]]) / np.sqrt(2) #hadamard HZH = X
#     return H @ D @ H

#number of memory and readout qubits
def QRNN(input_data,n_qubits,context_length=1,repeat_blocks=3,leak_rate=0.5,seed=42):

    #Set seed
    np.random.seed(seed)

    #Assert n_qubits is even and print
    assert n_qubits % 2 == 0, "n_qubits must be even"

    #Controlled power X-gate
    #C_X_pow = CXGate().power(leak_rate)
    #print(C_X_pow.to_matrix())
    #Partial SWAP
    p_SWAP = SwapGate().power(leak_rate)
    #print(p_SWAP.to_matrix())
    # X = controlled_X(leak_rate)
    # print(X)
    # C_X_pow = UnitaryGate(controlled_X(leak_rate), label=f"X^{leak_rate}").control()

    # print(C_X_pow.to_matrix())

    #U = scipy.stats.unitary_group.rvs(2**(n_qubits//2))#qs.quantum_info.random_unitary(2**(n_qubits//2)).data   # .data gives a numpy array
    #haar = UnitaryGate(U)

    #Create weights
    # W_in = np.random.normal(loc=np.pi/(8*context_length*repeat_blocks),scale=np.pi/(24*context_length*repeat_blocks), size=(n_qubits,context_length,3))
    # W_bias = np.random.normal(loc=np.pi/(12*context_length*repeat_blocks), scale=np.pi/(36*context_length*repeat_blocks), size=(n_qubits,3)) *0
    # W_entangle = np.random.normal(loc=0, scale=np.pi/(4*repeat_blocks), size=(2,n_qubits//2))

    #Create weights from uniform distribution
    W_in = np.random.uniform(
        low=np.pi / (6 * context_length),
        high=np.pi / (3 * context_length),
        size=(n_qubits//2, context_length, 3),
    )
    W_ent = np.random.uniform(
        low=np.pi / (8 * context_length),
        high=np.pi / (2 * context_length),
        size=(n_qubits//2, context_length),
    ) * 0
    W_bias = np.random.uniform(
        low=0,
        high=np.pi / (3 * context_length),
        size=(n_qubits, 3),
    )
    W_entangle = np.random.uniform(
        low=np.pi / (8),
        high=np.pi / (4),
        size=(2, n_qubits//2),
    )

    #Create quantum circuit
    q_mem = qs.circuit.QuantumRegister(n_qubits, 'memory')
    qc = qs.QuantumCircuit(q_mem, name='QRNN')

    #Get odd indices for measure and reset
    ind = [i for i in range(n_qubits) if i % 2 == 1]
    #Get even indices for unitaries
    even_qubits = [i for i in range(n_qubits) if i % 2 == 0]

    register_names = []

    for i in range(context_length-1,len(input_data)):
        t = []
        for j in range(context_length):
            t.append(input_data[i-j])
        t = np.array(t)

        for j in range(repeat_blocks):
            #qc.barrier()
            for k in range(0,n_qubits,2):
                encoding = encode_input(W_in[k//2],t)
                encoding2 = encode_input(W_in[k//2],t)
                phi, theta, omega = encoding
                bias1, bias2, bias3 = W_bias[k]
                phi2, theta2, omega2 = encoding2
                bias12, bias22, bias32 = W_bias[k+1]
                Rot(qc, phi=phi+ bias1, theta=theta+ bias2, omega=omega + bias3, wires=k)
                #Rot(qc, phi=phi2+ bias12, theta=theta2+ bias22, omega=omega2 + bias32, wires=k+1)
            #qc.barrier()
            for k in range(0,n_qubits,2):
                if n_qubits != 2:
                    ent_encode = encode_input(W_ent[k//2],t)
                    qc.crz(W_entangle[0,k//2]+ent_encode,k,(k+2)%n_qubits)

            #Haar random unitary
            #qc.append(haar, qargs=[qc.qubits[q] for q in even_qubits])
            
            #qc.barrier()


        #Memory exchange layer
        for k in range(0,n_qubits,2):
            #qc.h(k+1)
            qc.append(p_SWAP, [k, (k+1)])
        #qc.barrier()

    
        register_names.append(f'cr_{i}')
        temp = qs.circuit.ClassicalRegister(n_qubits//2, f'cr_{i}')
        qc.add_register(temp)
        # perform measurement and reset

        qc.measure(ind, temp)
        #qc.save_probabilities(qubits=ind,label=f'cr_{i}')
        qc.delay(2000)
        #qc.delay(12000) #add delay 64000dt #16000 is 64 microseconds on marrakesh #PUTTING DELAY AFTER RESET IS A BAD IDEA!
        qc.reset(ind)
        #qc.barrier()
        
    return qc, register_names

def encode_input(W_in, input_value):
    output = np.dot(input_value,W_in)
    return output

def Rot(qc, phi=0, theta=0, omega=0, wires=0):
    qc.rx(phi, wires)
    qc.ry(theta, wires)
    qc.rx(omega, wires)



def get_expectations_from_memory(shots):
    shots = np.array([list(map(int,word)) for item in shots for word in item.split()]).reshape(len(shots), -1, len(shots[0].split()[0]))
    expectation = np.mean(shots, axis=0)
    expectation = np.flip(expectation, axis=0)
    return expectation


def get_probability_matrix(result_data, identifiers, n_read_qubits):
    # Number of possible outcomes for n qubits (2^n)
    num_outcomes = 2 ** n_read_qubits
    
    # Time steps are defined by the length of the identifiers list
    time_steps = len(identifiers)

    # Initialize the features array (time_steps, num_outcomes)
    results = []
    for result in result_data:
        features = np.zeros((time_steps, num_outcomes))
        # Iterate over each time step
        for t, identifier in enumerate(identifiers):
            # Dynamically access the counts using getattr
            counts = getattr(result, identifier).get_counts()

            # Convert bitstring outcomes to integers
            outcome_integers = np.array([int(bitstring, 2) for bitstring in counts.keys()])
            # Create a histogram of the counts
            hist = np.zeros(num_outcomes)
            for outcome, count in zip(outcome_integers, counts.values()):
                hist[outcome] = count
            
            # Normalize the histogram to get probabilities
            features[t] = hist / np.sum(hist)
        results.append(features)
    
    results = np.array(results)
    #print(f"Shape of probability matrix: {results.shape}")
    return np.mean(results, axis=0)


def probs_to_expectation(matrix, n_read_qubits):
    num_basis_states = 2**n_read_qubits
    assert matrix.shape[1] == num_basis_states, "Number of columns must be 2^n"

    # Precompute binary representation of basis states
    basis_states = np.arange(num_basis_states)
    binary_basis = ((basis_states[:, None] >> np.arange(n_read_qubits)) & 1)

    # Compute expectation values for each qubit
    expectation_matrix = np.zeros((matrix.shape[0], n_read_qubits))
    for i in range(n_read_qubits):
        z_contributions = 1 - 2 * binary_basis[:, i]  # Maps 0 -> +1, 1 -> -1
        expectation_matrix[:, i] = np.dot(matrix, z_contributions)
    
    return expectation_matrix
