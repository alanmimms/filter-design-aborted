import math
import argparse
import subprocess
import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import io

def calculate_filter(freq_base_mhz, freq_top_mhz, common_l_uh, filter_z_ohms, pass_ripple_db):
    """
    Calculates the component values for a 3-pole, capacitively-coupled
    Chebyshev bandpass filter designed to operate at a specific impedance.
    This design assumes external impedance matching (e.g., transformers) and
    uses three identical, untapped LC tank resonators.
    """
    g_values = {
        0.1: [1.0316, 1.1474, 1.0316],
        0.5: [1.5963, 1.0967, 1.5963]
    }
    if pass_ripple_db not in g_values:
        print(f"Error: g-values for {pass_ripple_db}dB ripple are not in the table.")
        return None

    g1, g2, g3 = g_values[pass_ripple_db]
    f_base = freq_base_mhz * 1e6
    f_top = freq_top_mhz * 1e6
    L = common_l_uh * 1e-6
    f0 = math.sqrt(f_base * f_top)
    bw = f_top - f_base
    c_resonator = 1 / (((2 * math.pi * f0)**2) * L)
    
    c12 = c_resonator * (bw / f0) / math.sqrt(g1 * g2)
    c23 = c_resonator * (bw / f0) / math.sqrt(g2 * g3)

    results = {
        "parameters": {
            "Center Frequency (MHz)": f0 / 1e6,
            "Bandwidth (MHz)": bw / 1e6,
            "Filter Impedance (Ohms)": filter_z_ohms,
            "Ripple (dB)": pass_ripple_db
        },
        "bom": {
            "L1, L2, L3 (Inductors)": {"Value": common_l_uh, "Unit": "uH"},
            "C1, C2, C3 (Resonator Capacitors)": {"Value": c_resonator * 1e12, "Unit": "pF"},
            "C12 (Coupling Capacitor 1-2)": {"Value": c12 * 1e12, "Unit": "pF"},
            "C23 (Coupling Capacitor 2-3)": {"Value": c23 * 1e12, "Unit": "pF"}
        }
    }
    return results

def display_results(results):
    """Prints the calculated filter parameters and BOM in a readable format."""
    if not results: return
    print("--- Filter Design Parameters ---")
    for key, value in results["parameters"].items():
        print(f"{key:<28}: {value:.4f}")
    print("\n--- Bill of Materials (BOM) ---")
    for component, details in results["bom"].items():
        print(f"{component:<28}: {details['Value']:.4f} {details['Unit']}")

def generate_netlist(results, sim_fmin_mhz, sim_fmax_mhz, filter_z_ohms):
    """Generates a complete SPICE netlist for simulation."""
    if not results: return None
    
    bom = results['bom']
    l_val = bom['L1, L2, L3 (Inductors)']['Value']
    c_res_val = bom['C1, C2, C3 (Resonator Capacitors)']['Value']
    c12_val = bom['C12 (Coupling Capacitor 1-2)']['Value']
    c23_val = bom['C23 (Coupling Capacitor 2-3)']['Value']

    netlist = f"""* 3-Pole BPF for {results['parameters']['Center Frequency (MHz)']} MHz
.title 3-Pole Chebyshev Bandpass Filter

* --- Components ---
* Source and Load
VIN 1 0 AC 1
RIN 1 0 {filter_z_ohms}
RLOAD 4 0 {filter_z_ohms}

* Resonator 1
L1 2 0 {l_val}u
C1 2 0 {c_res_val}p

* Resonator 2
L2 3 0 {l_val}u
C2 3 0 {c_res_val}p

* Resonator 3
L3 4 0 {l_val}u
C3 4 0 {c_res_val}p

* Coupling Capacitors
C12 2 3 {c12_val}p
C23 3 4 {c23_val}p

* --- Simulation Command ---
.control
ac dec 1000 {sim_fmin_mhz}Meg {sim_fmax_mhz}Meg
print vr(V(4)) vi(V(4))
exit
.endc

.end
"""
    return netlist

def run_and_plot_spice(netlist, base_filename):
    """Runs ngspice and plots the output."""
    if not netlist: return

    netlist_filename = f"{base_filename}.cir"
    log_filename = f"{base_filename}.log"

    try:
        with open(netlist_filename, 'w') as f:
            f.write(netlist)
        
        print(f"\nRunning ngspice on '{netlist_filename}'...")
        # Capture the standard output which will contain our data
        process_result = subprocess.run(
            ['ngspice', '-b', '-o', log_filename, netlist_filename], 
            check=True, 
            capture_output=True, 
            text=True
        )
        print("ngspice simulation complete.")

        # --- Plotting ---
        # The data is now in the stdout of the completed process
        stdout_data = process_result.stdout
        
        # Robustly parse the stdout data by finding the start of the data block.
        lines = stdout_data.splitlines()
        data_start_index = -1
        for i, line in enumerate(lines):
            # A typical ngspice data block starts after a line with variable names
            if 'Index' in line and 'frequency' in line:
                data_start_index = i + 2  # Data starts 2 lines after the '---' line
                break
        
        if data_start_index == -1:
            raise ValueError("Could not find data header in ngspice stdout.")

        # Extract only the clean data lines into an in-memory buffer
        clean_data_string = "\n".join(lines[data_start_index:])
        
        # Use np.loadtxt on the cleaned data string
        data = np.loadtxt(io.StringIO(clean_data_string))
        
        # Column 0 is index, 1 is frequency, 2 is real, 3 is imaginary
        freq = data[:, 1]
        vout_real = data[:, 2]
        vout_imag = data[:, 3]
        vout = vout_real + 1j * vout_imag
        
        gain_db = 20 * np.log10(np.abs(vout))

        plt.figure(figsize=(10, 6))
        plt.plot(freq / 1e6, gain_db)
        plt.title('Filter Frequency Response (S21)')
        plt.xlabel('Frequency (MHz)')
        plt.ylabel('Gain (dB)')
        plt.grid(True)
        plt.show()

    except FileNotFoundError:
        print("\nError: 'ngspice' command not found.")
        print("Please ensure ngspice is installed and in your system's PATH.")
    except subprocess.CalledProcessError:
        print("\nError: ngspice simulation failed. Check the log file for details.")
    except Exception as e:
        print(f"\nAn error occurred during plotting: {e}")
        print("Please ensure numpy and matplotlib are installed: pip install numpy matplotlib")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Design and simulate a 3-pole Chebyshev bandpass filter.")
    parser.add_argument('--fmin', type=float, default=13.5, help='Lower frequency of the passband in MHz.')
    parser.add_argument('--fmax', type=float, default=18.5, help='Upper frequency of the passband in MHz.')
    parser.add_argument('--l', type=float, default=4.0, help='Inductance of each resonator in uH.')
    parser.add_argument('--z', type=int, default=200, help='Characteristic impedance of the filter in Ohms.')
    parser.add_argument('--ripple', type=float, default=0.1, help='Passband ripple in dB (0.1 or 0.5).')
    
    parser.add_argument('--generate-netlist', action='store_true', help='Generate a SPICE netlist and print it.')
    parser.add_argument('--run-sim', action='store_true', help='Run ngspice simulation and plot the results.')
    
    parser.add_argument('--sim-fmin', type=float, help='Lower frequency bound for the simulation plot in MHz.')
    parser.add_argument('--sim-fmax', type=float, help='Upper frequency bound for the simulation plot in MHz.')

    args = parser.parse_args()

    filter_data = calculate_filter(args.fmin, args.fmax, args.l, args.z, args.ripple)
    
    if filter_data:
        display_results(filter_data)

        sim_fmin = args.sim_fmin if args.sim_fmin else args.fmin * 0.5
        sim_fmax = args.sim_fmax if args.sim_fmax else args.fmax * 1.5
        
        netlist = generate_netlist(filter_data, sim_fmin, sim_fmax, args.z)

        if args.generate_netlist or args.run_sim:
            print("\n--- Generated SPICE Netlist ---")
            print(netlist)
        
        if args.run_sim:
            run_and_plot_spice(netlist, os.path.splitext(os.path.basename(sys.argv[0]))[0])
