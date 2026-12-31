import pybamm 
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd 
import os


np.random.seed(42)
all_runs=[]

for episode in range (1500):
                #crate setup
                base_c = np.random.uniform(0.2, 1.5)
                gust_std = np.random.uniform(0.05,0.25)
                initial_soc = np.random.uniform(0.5, 1.0)
                time = np.arange(0,10200,1)
                
                #drive            
                current = np.full(len(time),  base_c)
                window = 20
                raw_noise = np.random.normal(0, gust_std, size=len(time))
                kernel = np.ones(window) / window
                gusts = np.convolve(raw_noise, kernel, mode="same")
                temp = np.random.uniform(278.15, 313.15)
                current = current + gusts
                n_bursts = np.random.randint(2, 6)
               
                for bursts in range(n_bursts) :        
                        Start = np.random.randint(0, 7000)
                        height = np.random.uniform(0.3, 0.7)
                        duration = np.random.randint(30, 61)
                        current[Start:Start+duration] += height
                        current = np.clip(current, 0.1, 2.5)
                model =pybamm.lithium_ion.SPM()
                parameter_values = pybamm.ParameterValues("Chen2020")
                parameter_values.update({"Ambient temperature [K]": temp})
                
                
                Q =  parameter_values["Nominal cell capacity [A.h]"]
                current_amps = current * Q
                data = np.column_stack([time, current_amps])
                experiment = pybamm.Experiment([
                    pybamm.step.current(data, termination="<3.0 V")
                ])
               

                sim = pybamm.Simulation(model, parameter_values=parameter_values, experiment=experiment)
                sim.solve(initial_soc=initial_soc)

                
                capacity = sim.solution["Discharge capacity [A.h]"].entries
                t_sol = sim.solution["Time [s]"].entries           
                voltage = sim.solution["Voltage [V]"].entries           
                current = sim.solution["Current [A]"].entries
                capacity = sim.solution["Discharge capacity [A.h]"].entries

                
                SoC = initial_soc - capacity/Q
               
                t_1hz = np.arange(0, int(t_sol[-1]) + 1)
                v_1hz = np.interp(t_1hz, t_sol, voltage)
                c_1hz = np.interp(t_1hz, t_sol, current)
                voltage_noisy = v_1hz + np.random.normal(0, 0.005, len(t_1hz))
                soc_1hz = np.interp(t_1hz, t_sol, SoC)

                run_df = pd.DataFrame({
                        "base_c": base_c,
        
                        "time": t_1hz,
                        "soc": soc_1hz,
                        "voltage": v_1hz,
                        "current": c_1hz,
                        "voltage_noisy": voltage_noisy,
                        "Episode_id": episode,
                        "temperature_k": temp, 
                        "initial_soc": initial_soc,
                        "gust_std": gust_std,
                        "n_bursts" : n_bursts,
                })
                all_runs.append(run_df)

TTD = pd.concat(all_runs, ignore_index=True)
print(TTD.head())
print(TTD.describe())

TTD["time_left_s"] = TTD.groupby("Episode_id")["time"].transform("max") - TTD["time"]

print(TTD.head())
print(TTD.describe())

TTD.to_csv("capture_timeleft1hz_v2.csv", index=False)
script_dir = os.path.dirname(os.path.abspath(__file__))
file_path = os.path.join(script_dir, "capture_timeleft1hz_v2.csv")
TTD.to_csv(file_path, index=False)
load_capture = pd.read_csv("capture_timeleft1hz_v2.csv")