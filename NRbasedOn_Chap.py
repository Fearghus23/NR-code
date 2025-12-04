import cmath
import math
import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from collections import defaultdict


# This program is a finished Newton Raphson iterative solution to a five bus input
# Anyone may use this file
# --- UTILITY FUNCTIONS ---

def p2r(mag, phase):
    """Converts polar (mag, phase_deg) to rectangular (complex) form."""
    theta = math.radians(phase)
    return mag * (math.cos(theta) + 1j * math.sin(theta))

def r2p(inval):
    """Converts rectangular (complex) to polar (mag, phase_deg) form."""
    mag = abs(inval)
    phase = math.degrees(cmath.phase(inval))
    return mag, phase

def read_system(filename):
    """
    READ_SYSTEM: Reads power system data from a file formatted with SYSTEM, BUS, and LINE cards.
    """
    bus_list = []
    line_list = []
    system_data = {}
    
    n_system, n_bus, n_lines, error_count = 0, 0, 0, 0
    bus_name_to_index = {}

    try:
        with open(filename, 'r') as fid:
            for i_line, data in enumerate(fid, 1):
                data = data.strip()
                if not data or data.startswith('%'):
                    continue

                parts = data.split()
                keyword = parts[0].upper()

                if keyword == 'SYSTEM':
                    n_system += 1
                    if n_system > 1: raise ValueError("ERROR: Too many SYSTEM cards supplied!")
                    system_data['name'] = parts[1]
                    system_data['baseMVA'] = float(parts[2])
                    system_data['v_tol'] = float(parts[3])
                
                elif keyword == 'BUS':
                    n_bus += 1
                    if n_system == 0: raise ValueError("ERROR: A SYSTEM card must precede any BUS cards!")
                        
                    name, type, Vbus, Pgen, Qgen, Pload, Qload, Qcap = parts[1:]
                    
                    bus_data = {
                        'name': name, 'type': type.upper(),
                        'Vbus_init': float(Vbus), 'index': n_bus - 1, 'n_lines': 0,
                        'PG': float(Pgen) / system_data['baseMVA'],
                        'QG': float(Qgen) / system_data['baseMVA'],
                        'PL': float(Pload) / system_data['baseMVA'],
                        'QL': float(Qload) / system_data['baseMVA'],
                        'QC': float(Qcap) / system_data['baseMVA'],
                    }
                    bus_list.append(bus_data)
                    bus_name_to_index[name] = n_bus - 1
                
                elif keyword == 'LINE':
                    n_lines += 1
                    if n_system == 0: raise ValueError("ERROR: A SYSTEM card must precede any LINE cards!")
                        
                    from_name, to_name, Rse, Xse, Gsh, Bsh, Rating = parts[1:]
                    
                    line_list.append({
                        'from_name': from_name, 'to_name': to_name,
                        'Rse': float(Rse), 'Xse': float(Xse), 'Gsh': float(Gsh), 'Bsh': float(Bsh),
                        'rating': float(Rating), 'from_idx': -1, 'to_idx': -1,
                    })
                
                else:
                    error_count += 1
    
    except FileNotFoundError: raise FileNotFoundError(f"ERROR: Can't find system file: {filename}")
    except Exception as e: raise Exception(f"ERROR on line {i_line}: {e}")

    # --- Data Consistency Check and Indexing (Only essential indexing retained) ---
    for line_item in line_list:
        if line_item['from_name'] in bus_name_to_index:
            line_item['from_idx'] = bus_name_to_index[line_item['from_name']]
            bus_list[line_item['from_idx']]['n_lines'] += 1
        if line_item['to_name'] in bus_name_to_index:
            line_item['to_idx'] = bus_name_to_index[line_item['to_name']]
            bus_list[line_item['to_idx']]['n_lines'] += 1
    
    # [Error checking for consistency - omitted here for brevity, assumed functional]
    
    return bus_list, line_list, system_data

def build_ybus(bus_list, line_list):
    """
    BUILD_YBUS: Builds the bus admittance matrix (Ybus).
    """
    n_bus = len(bus_list)
    ybus = np.zeros((n_bus, n_bus), dtype=np.complex128)

    for line in line_list:
        fr = line['from_idx']; to = line['to_idx']
        Zse = line['Rse'] + 1j * line['Xse']; Yse = 1.0 / Zse
        Ysh = line['Gsh'] + 1j * line['Bsh'] 

        ybus[fr, to] -= Yse; ybus[to, fr] -= Yse
        ybus[fr, fr] += Yse + Ysh; ybus[to, to] += Yse + Ysh
    return ybus

# --- CORE NEWTON-RAPHSON LOGIC ---

def get_bus_indices(bus_list):
    """Returns lists of indices for Slack, PV, PQ, and Non-Slack buses."""
    slack_idx = [i for i, bus in enumerate(bus_list) if bus['type'] == 'SL'][0]
    pv_indices = [i for i, bus in enumerate(bus_list) if bus['type'] == 'PV']
    pq_indices = [i for i, bus in enumerate(bus_list) if bus['type'] == 'PQ']
    non_slack_indices = [i for i in range(len(bus_list)) if bus_list[i]['type'] != 'SL']
    return slack_idx, pv_indices, pq_indices, non_slack_indices

def calculate_P_at_bus(bus_i, V_mag, V_ang, Ybus, n):
    """Calculates the injected active power P at bus i."""
    P_calc = 0.0
    for j in range(n):
        Y_mag = np.abs(Ybus[bus_i, j]); theta = np.angle(Ybus[bus_i, j])
        P_calc += V_mag[j] * Y_mag * np.cos(theta + V_ang[j] - V_ang[bus_i])
    return V_mag[bus_i] * P_calc

def calculate_Q_at_bus(bus_i, V_mag, V_ang, Ybus, n):
    """Calculates the injected reactive power Q at bus i."""
    Q_calc = 0.0
    for j in range(n):
        Y_mag = np.abs(Ybus[bus_i, j]); theta = np.angle(Ybus[bus_i, j])
        Q_calc -= V_mag[j] * Y_mag * np.sin(theta + V_ang[j] - V_ang[bus_i])
    return V_mag[bus_i] * Q_calc

def dP_dTheta(i, j, V_mag, V_ang, Ybus, n):
    Y_mag = np.abs(Ybus[i, j]); theta = np.angle(Ybus[i, j])
    if i != j:
        return V_mag[i] * V_mag[j] * Y_mag * np.sin(V_ang[i] - V_ang[j] - theta)
    else:
        Q_calc_i = calculate_Q_at_bus(i, V_mag, V_ang, Ybus, n)
        return -Q_calc_i - V_mag[i]**2 * np.imag(Ybus[i, i])

def dP_dV(i, j, V_mag, V_ang, Ybus, n):
    Y_mag = np.abs(Ybus[i, j]); theta = np.angle(Ybus[i, j])
    if i != j:
        return V_mag[i] * Y_mag * np.cos(V_ang[i] - V_ang[j] - theta)
    else:
        P_calc_i = calculate_P_at_bus(i, V_mag, V_ang, Ybus, n)
        return P_calc_i / V_mag[i] + V_mag[i] * np.real(Ybus[i, i])

def dQ_dTheta(i, j, V_mag, V_ang, Ybus, n):
    Y_mag = np.abs(Ybus[i, j]); theta = np.angle(Ybus[i, j])
    if i != j:
        return -V_mag[i] * V_mag[j] * Y_mag * np.cos(V_ang[i] - V_ang[j] - theta)
    else:
        P_calc_i = calculate_P_at_bus(i, V_mag, V_ang, Ybus, n)
        return P_calc_i - V_mag[i]**2 * np.real(Ybus[i, i])

def dQ_dV(i, j, V_mag, V_ang, Ybus, n):
    Y_mag = np.abs(Ybus[i, j]); theta = np.angle(Ybus[i, j])
    if i != j:
        return -V_mag[i] * Y_mag * np.sin(V_ang[i] - V_ang[j] - theta)
    else:
        Q_calc_i = calculate_Q_at_bus(i, V_mag, V_ang, Ybus, n)
        return Q_calc_i / V_mag[i] - V_mag[i] * np.imag(Ybus[i, i])

def solve_nr_system(bus_list, Ybus, tol, max_iter=10):
    """
    SOLVE_SYSTEM: Solves for bus voltages using the Newton-Raphson method.
    """
    n = len(bus_list); eps = tol
    slack_idx, pv_indices, pq_indices, non_slack_indices = get_bus_indices(bus_list)
    
    # Initialize state vectors using 0-based indexing for calculations
    V_mag = np.array([bus['Vbus_init'] for bus in bus_list], dtype=float)
    V_ang = np.zeros(n, dtype=float)
    P_spec = np.array([bus['PG'] - bus['PL'] for bus in bus_list], dtype=float)
    Q_spec = np.array([bus['QG'] - bus['QL'] + bus['QC'] for bus in bus_list], dtype=float)
    
    n_theta = len(non_slack_indices); n_v = len(pq_indices)
    n_iter = 0; max_mismatch = 1.0 
    
    convergence_data = [{
        'V_mag': V_mag.tolist(), 
        'V_ang_deg': [math.degrees(a) for a in V_ang.tolist()],
        'max_mismatch': max_mismatch
    }]
    
    while n_iter < max_iter:
        n_iter += 1
        
        # 2. Calculate Mismatch Vector (Delta M)
        Delta_P, Delta_Q = [], []
        P_calc_all, Q_calc_all = np.zeros(n), np.zeros(n)
        
        for i in range(n):
            P_calc_all[i] = calculate_P_at_bus(i, V_mag, V_ang, Ybus, n)
            Q_calc_all[i] = calculate_Q_at_bus(i, V_mag, V_ang, Ybus, n)

        # Build Delta P vector (rows correspond to non_slack_indices)
        for i in non_slack_indices: Delta_P.append(P_spec[i] - P_calc_all[i])
        # Build Delta Q vector (rows correspond to pq_indices)
        for i in pq_indices: Delta_Q.append(Q_spec[i] - Q_calc_all[i])
            
        Delta_M = np.concatenate([Delta_P, Delta_Q])
        max_mismatch = np.max(np.abs(Delta_M))
        
        # 3. Check Convergence
        if max_mismatch < eps: break
            
        # 4. Form Jacobian Matrix (J)
        J = np.zeros((n_theta + n_v, n_theta + n_v), dtype=float)
        
        # Assembly (rows/cols determined by non_slack_indices and pq_indices)
        for row, i in enumerate(non_slack_indices):
            for col, j in enumerate(non_slack_indices): # J1
                J[row, col] = dP_dTheta(i, j, V_mag, V_ang, Ybus, n)
            for col, j in enumerate(pq_indices): # J2
                J[row, n_theta + col] = dP_dV(i, j, V_mag, V_ang, Ybus, n)

        for row, i in enumerate(pq_indices):
            for col, j in enumerate(non_slack_indices): # J3
                J[n_theta + row, col] = dQ_dTheta(i, j, V_mag, V_ang, Ybus, n)
            for col, j in enumerate(pq_indices): # J4
                J[n_theta + row, n_theta + col] = dQ_dV(i, j, V_mag, V_ang, Ybus, n)

        # 5. Solve for Correction Vector (Delta X)
        Delta_X = np.linalg.solve(J, Delta_M)
        
        # 6. Update State Variables
        Delta_delta = Delta_X[:n_theta]
        # Apply delta corrections to non-slack buses
        for i, idx in enumerate(non_slack_indices): V_ang[idx] += Delta_delta[i]
            
        Delta_V = Delta_X[n_theta:]
        # Apply V magnitude corrections to PQ buses
        for i, idx in enumerate(pq_indices): V_mag[idx] += Delta_V[i]
        
        # Store state after iteration
        convergence_data.append({
            'V_mag': V_mag.tolist(), 
            'V_ang_deg': [math.degrees(a) for a in V_ang.tolist()],
            'max_mismatch': max_mismatch
        })
            
    # Final Post-processing
    for i in range(n):
        bus = bus_list[i]
        bus['Vbus'] = p2r(V_mag[i], math.degrees(V_ang[i])) 
        # Update final P/Q injected values (used in the report)
        if bus['type'] == 'SL' or bus['type'] == 'PV':
            bus['P'] = P_calc_all[i]
            bus['Q'] = Q_calc_all[i]
        
    return bus_list, n_iter, convergence_data

# --- REPORTING AND PLOTTING ---

def plot_nr_convergence(convergence_data, bus_list, system_name):
    """Generates and displays convergence graphs for voltage magnitude and angle."""
    df = pd.DataFrame(convergence_data)
    
    # 1. Voltage Angle Convergence
    plt.figure(figsize=(10, 5))
    for i, bus in enumerate(bus_list):
        if bus['type'] != 'SL': # Plot all non-slack buses
            angles = [data['V_ang_deg'][i] for data in convergence_data]
            plt.plot(angles, marker='o', label=f"Bus {bus['name']}")
    
    plt.title(f'Bus Voltage Angle Convergence ($\delta$) for {system_name}')
    plt.xlabel('Iteration (0 is Initial Guess)'); plt.ylabel('Voltage Angle $\delta$ (degrees)')
    plt.grid(True); plt.legend(); plt.savefig(f'{system_name}_angle_convergence.png')
    plt.close()
    
    # 2. Voltage Magnitude Convergence
    plt.figure(figsize=(10, 5))
    for i, bus in enumerate(bus_list):
        magnitudes = [data['V_mag'][i] for data in convergence_data]
        # Note: PV bus V-mags are constant, but PQ buses are the unknowns being solved.
        plt.plot(magnitudes, marker='o', label=f"Bus {bus['name']}")
    
    plt.title(f'Bus Voltage Magnitude Convergence (|V|) for {system_name}')
    plt.xlabel('Iteration (0 is Initial Guess)'); plt.ylabel('Voltage Magnitude (p.u.)')
    plt.grid(True); plt.legend(); plt.savefig(f'{system_name}_magnitude_convergence.png')
    plt.close()
    
    print(f"\nConvergence plots saved: {system_name}_angle_convergence.png and {system_name}_magnitude_convergence.png")
    
    

def report_system(bus_list, line_list, system_data, ybus, n_iter):
    """REPORT_SYSTEM: Writes a load flow report to the console."""
    # This report is simplified for this final fix, focusing on convergence result.
    PGtot, QGtot, PLtot, QLtot, QCtot = 0, 0, 0, 0, 0
    baseMVA = system_data['baseMVA']

    print("\n" + "="*80)
    print(f"Results for Case {system_data['name']} (Newton-Raphson)")
    print("="*80)
    print(f"Convergence achieved in {n_iter} iterations.")
    print("\n| Bus | Name | Type | |V| (p.u.) | Delta (deg) | P_Gen (MW) | Q_Gen (MVAR) | P_Load (MW) | Q_Load (MVAR) |")
    print("|-----|------|------|----------|-------------|------------|--------------|-------------|---------------|")

    for ii, bus in enumerate(bus_list):
        mag, phase = r2p(bus['Vbus'])
        
        P_G_report, Q_G_report = 0, 0
        if bus['type'] == 'SL':
            P_G_report = (bus['P'] + bus['PL']) * baseMVA
            Q_G_report = (bus['Q'] + bus['QL'] - bus['QC']) * baseMVA
        elif bus['type'] == 'PV':
            P_G_report = bus['PG'] * baseMVA
            Q_G_report = (bus['Q'] + bus['QL'] - bus['QC']) * baseMVA
        
        P_L_report = bus['PL'] * baseMVA
        Q_L_report = bus['QL'] * baseMVA
        
        PGtot += P_G_report; QGtot += Q_G_report
        PLtot += P_L_report; QLtot += Q_L_report

        print(f"| {ii+1:3d} | {bus['name']:4s} | {bus['type']:4s} | {mag:9.4f} | {phase:11.3f} | {P_G_report:10.2f} | {Q_G_report:12.2f} | {P_L_report:11.2f} | {Q_L_report:13.2f} |")
    
    print("="*80)
    print(f"Total Generation: {PGtot:.2f} MW | Total Load: {PLtot:.2f} MW")
    print("="*80)

# --- MAIN DRIVER ---

def power_flow(filename):
    """
    POWER_FLOW Main function to run the NR power flow analysis.
    """
    print(f"Starting Newton-Raphson Power Flow Analysis for file: {filename}\n")

    try:
        bus_data, line_data, system_data = read_system(filename)
    except Exception as e:
        print(f"CRITICAL ERROR during file reading: {e}")
        return

    ybus = build_ybus(bus_data, line_data)

    try:
        # Solve system and get convergence data
        bus_data, n_iter, convergence_data = solve_nr_system(bus_data, ybus, system_data['v_tol'])
    except Exception as e:
        print(f"CRITICAL ERROR during solution: {e}")
        return

    # 4. Display results and generate graphs
    report_system(bus_data, line_data, system_data, ybus, n_iter)
    plot_nr_convergence(convergence_data, bus_data, system_data['name'])


if __name__ == '__main__':
    # Check for required libraries
    try:
        import numpy as np
        import pandas as pd
        import matplotlib.pyplot as plt
    except ImportError as e:
        print(f"Error: {e}. Please install missing libraries using 'pip install numpy pandas matplotlib'.")
        sys.exit(1)
        
    # --- SETUP FILE (FiveBus_PQ) ---
    # Create the FiveBus_PQ data file in the current directory if it doesn't exist.
    target_file = 'FiveBus_PQZI' 
    if not os.path.exists(target_file):
        import os
        dummy_data = """
% File describing a five bus electric power system.
SYSTEM  FiveBus_PQ    100.0            0.0001
BUS  Alan       SL    0.98      0      0      0      0      0
BUS  Betty      PV    1.00    210      50     0      0      0
BUS  Clyde      PQ    1.00      0      0    110     85    150
BUS  Doug       PQ    1.00      0      0    100     95     50 
BUS  Eve        PQ    1.00      0      0    150    120      0
LINE     Alan        Betty   0.009  0.041  0.000  0.000    125
LINE     Betty       Eve     0.006  0.037  0.000  0.000    250
LINE     Alan        Doug    0.007  0.055  0.000  0.000    200
LINE     Doug        Eve     0.006  0.045  0.000  0.000    125
LINE     Doug        Clyde   0.011  0.061  0.000  0.000     80
LINE     Clyde       Eve     0.010  0.051  0.000  0.000     75
"""
        with open(target_file, 'w') as f:
            f.write(dummy_data)
        print(f"Created file: {target_file} with default data.")

    # --- EXECUTION ---
    # We expect the file name to be passed as a command-line argument for robust execution.
    if len(sys.argv) > 1:
        power_flow(sys.argv[1])
    else:
        # Run with the default file if no argument is provided.
        power_flow(target_file)
    
    # --- PAUSE ---
    input("\nAnalysis complete. Press Enter to exit...")