# %%
# %%
import numpy as np
import qiskit as qs
from qiskit.circuit.library import TwoLocal

import matplotlib.pyplot as plt
from qiskit_aer import AerSimulator as Aer
from qiskit import transpile,qpy
from qiskit_aer.primitives import SamplerV2
from qiskit_aer.noise import NoiseModel
from sklearn.linear_model import LinearRegression,Ridge
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_ibm_runtime import QiskitRuntimeService
from sklearn.metrics import mean_squared_error,root_mean_squared_error
from scipy import stats
import time
import logging
import QRNN as QRNN
from datetime import datetime
from multiprocessing import Pool
from matplotlib.animation import FuncAnimation
import pickle
from joblib import Parallel, delayed
from qiskit.circuit.library import XGate, YGate
from qiskit.transpiler import InstructionProperties
from qiskit.transpiler import PassManager
from qiskit.circuit.equivalence_library import (
    SessionEquivalenceLibrary as sel,
)
from qiskit.transpiler.passes import BasisTranslator
from qiskit.transpiler.passes.scheduling import (
    ALAPScheduleAnalysis,
    ASAPScheduleAnalysis,
    PadDynamicalDecoupling,
)

from qiskit_aer.noise import (
    NoiseModel,
    QuantumError,
    ReadoutError,
    depolarizing_error,
    pauli_error,
    thermal_relaxation_error,
)

date = str(datetime.now())
seed = 41


#params
n_shots = 10000 

#number of memory and readout qubits
n_mem_qubits = 4
n_read_qubits = 4
context_length = 1
repeat_blocks = 1
#Fractions of Pi leak rates to test
leak_rates = [np.pi * i / 20 for i in range(1, 21)]
#leak_rates = [.05,.1,.15,.2,.25,.3,.35,.4,.45,.5,.55,.6,.65,.7,.75,.8,.85,.9,.95,1]
#Create list of leak rates from 0.1 to 1.0 in steps of 0.1
# leak_rates = [0.05 * i for i in range(1, 21)]
# print(leak_rates)
n_qubits = n_mem_qubits + n_read_qubits

# %%
train_input_signal = np.load('./data/random_time_series.npy')

# %%
# #Get circuit
for leak_rate in leak_rates:
    qc, register_names = QRNN.QRNN(train_input_signal,n_qubits=n_qubits,context_length=context_length,repeat_blocks=repeat_blocks,leak_rate=leak_rate,seed=seed)

    backend = Aer(method='statevector')
    sampler = SamplerV2()
    t_qc = generate_preset_pass_manager(optimization_level=3,backend=backend).run(qc)

    #Add batched_shots_gpu to backend options
    print(sampler._options.backend_options)
    print('Depth of circuit: ')
    print(t_qc.depth())
    print('OPS:')
    print(t_qc.count_ops())


    # %%
    result = backend.run(t_qc).result()#[sampler.run([t_qc], shots=n_shots).result()[0].data]
    result_data = result.data(0)
    probs = np.zeros((len(register_names), 2**(n_qubits//2)), dtype=float)
    for step_index, label in enumerate(register_names):
        probs[step_index] = np.asarray(result_data[label], dtype=float)
    # result = [sampler.run([t_qc], shots=n_shots).result()[0].data]
    # probs = QRNN.get_probability_matrix(result, register_names, n_qubits//2)
    # expectation_values = QRNN.probs_to_expectation(probs,n_qubits//2)
    labels = train_input_signal

    # %%
    np.save(f'./results/stmc/prob_values_{n_shots}_shots_{n_qubits}_qubits_rep{repeat_blocks}_{leak_rate}', probs)
    #np.save(f'./results/stmc/prob_values_{n_shots}_shots_{n_qubits}_qubits_rep{repeat_blocks}_{date}_{leak_rate}', probs)

    # # %%
    # import numpy as np
    # from sklearn.linear_model import LinearRegression
    # from sklearn.metrics import mean_squared_error

    # max_delay = 100
    # rmse_per_delay = []

    # for delay in range(0, max_delay + 1):
    #     # Align data
    #     if delay == 0:
    #         X = probs        # features at time t
    #         y = labels            # target u(t - delay)
    #     else:
    #         X = probs[delay:]        # features at time t
    #         y = labels[:-delay]            # target u(t - delay)

    #     # Train linear regression
    #     model = LinearRegression()
    #     model.fit(X, y)

    #     # Predict
    #     y_pred = model.predict(X)

    #     # RMSE
    #     rmse = np.sqrt(mean_squared_error(y, y_pred))
    #     rmse_per_delay.append(rmse)
       
    # np.save(f'./results/stmc/rmse_delay_values_{n_shots}_shots_{n_qubits}_qubits_rep{repeat_blocks}_{date}_{leak_rate}', rmse_per_delay)




    # # %%
    # import numpy as np
    # import matplotlib.pyplot as plt

    # delays = np.arange(0, max_delay + 1)

    # plt.figure(figsize=(8, 5))

    # # --- Shaded regions ---
    # # plt.axvspan(
    # #     0, 20,
    # #     color="gray",
    # #     alpha=0.15,
    # #     #label="Linear Region"
    # # )

    # # plt.axvspan(
    # #     20, max_delay,
    # #     color="blue",
    # #     alpha=0.07,
    # #     #label="Log Region"
    # # )

    # # RMSE curve
    # plt.plot(delays, rmse_per_delay, linewidth=2, label="QESN")

    # # Baseline
    # plt.axhline(
    #     y=0.29,
    #     linestyle="--",
    #     linewidth=2,
    #     color="green",
    #     label=r"Random Guess $\sqrt{\mathrm{Var(U(0,1))}}$"
    # )

    # # Semi-log x-axis
    # plt.xscale("symlog", linthresh=20)

    # # TICKS 
    # linear_ticks = [0, 10, 20]
    # log_ticks = [20, 100]
    # plt.xticks(linear_ticks + log_ticks)

    # # Transition line
    # plt.axvline(
    #     x=20,
    #     color="red",
    #     linestyle=":",
    #     linewidth=1.5,
    #     alpha=0.8,
    #     label="Log Scale Transition"
    # )

    # # Labels
    # plt.title("RMSE vs Time Delay", fontsize=24)
    # plt.xlabel("Time Delay (m)", fontsize=18)
    # plt.ylabel("RMSE", fontsize=18)
    # plt.ylim(min(rmse_per_delay), 0.3)

    # plt.xticks(fontsize=18)
    # plt.yticks(fontsize=18)

    # plt.grid(True, which="both")
    # plt.legend(fontsize=14, loc="lower right")

    # plt.tight_layout()
    # plt.savefig(f'./results/stmc/rmse_delay_plot_{n_shots}_shots_{n_qubits}_qubits_rep{repeat_blocks}_{date}_{leak_rate}.pdf')
    # #plt.show()



