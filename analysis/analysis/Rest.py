#!/usr/bin/env python3

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from analysis import SpikefileNest
from .PlotHelper import add_goal_zone, add_obstacles, add_tmaze, add_all_goal_zones
from scipy.interpolate import griddata
import pickle
import csv
import powerlaw 
from scipy.stats import lognorm
import seaborn as sns
from scipy.fft import fft, fftfreq
from scipy.optimize import curve_fit
from scipy.stats import linregress
from scipy import signal



class Rest():

    def __init__(self, data_path,fig_path):
        self.data_path= data_path
        

        self.fig_path = fig_path

        self.read_sim_data(data_path=data_path)
        self.plot_rates_of_chain()
        #self.layer2_firing()
    
    def power_law(self, x, alpha):
        return x ** -alpha
   
    def read_sim_data(self, data_path='../network', sim_file='sim_params.json', tr_file='trials_params.dat'):
        """
        """
        self.sim_file_path = os.path.join(data_path, sim_file)
        trial_data_path = os.path.join(data_path, tr_file)
        with open(self.sim_file_path, "r") as f:
            self.sim_dict = json.load(f)     
        with open('../network/env_params.json', 'r') as f:
            self.env_dict = json.load(f)
        self.trial_type = []
        self.max_tr_dur =[]
        self.t_inits = []

        with open(trial_data_path, 'r') as f:
            reader = csv.DictReader(f, delimiter="\t")
            
            for row in reader:
                self.trial_type.append(row["trial_type"])
                self.max_tr_dur.append(float(row["max_tr_dur"]))
        t= 0
        for i in range(len(self.trial_type)):
            self.t_inits.append(t)
            t += self.max_tr_dur[i]

    
    def layer2_firing(self):
        
        # PLOTTING Firing rate of recurrent_layer EXC and INH
        filename = "layer2-0.gdf"
        file_path = os.path.join(self.data_path, filename)
        
        data = pd.read_csv(file_path, sep='\t',header=2)

        # Get first and last time points
        start_time = data["time_ms"].min()
        end_time = data["time_ms"].max()
        
        stim_path = os.path.join(self.data_path, 'stim_time.npy')
        if os.path.exists(stim_path):
            with open(stim_path, 'rb') as f:
                self.stimulus_time_On = np.load(f, allow_pickle=True).tolist()
        else:
            self.stimulus_time_On = []


        # Define bin size
        bin_size = 5  # ms

        # Create bins
        bins = np.arange(start_time, end_time + bin_size, bin_size)
        data["bin"] = pd.cut(data["time_ms"], bins, right=False, labels=np.arange(len(bins)-1))

        # Count unique neurons per bin
        firing_counts = data.groupby("bin")["sender"].nunique().reset_index()
        firing_counts.columns = ["Time Bin", "Unique Neuron Count"]

        # Convert bin indices to actual time values for plotting
        firing_counts["Time (ms)"] = bins[firing_counts["Time Bin"].astype(int)]

        # Create figure and axis
        fig, ax = plt.subplots(figsize=(10, 5))

        # Plot firing rate over time
        ax.plot(firing_counts["Time (ms)"], firing_counts["Unique Neuron Count"], marker='o', linestyle='-', label="Firing Rate")

        # Add vertical lines at the beginning and end of each stimulus-on period
        stim_start_added = False
        stim_end_added = False

        for t_begin, t_end in self.stimulus_time_On:
            ax.axvline(t_begin, color='r', linestyle='--', linewidth=1.5, label="Stimulus Start" if not stim_start_added else "")
            ax.axvline(t_end, color='g', linestyle='--', linewidth=1.5, label="Stimulus End" if not stim_end_added else "")
            stim_start_added = True
            stim_end_added = True

        # Labels and title
        ax.set_xlabel("Time (ms)")
        ax.set_ylabel("Number of Unique Neurons Spiking")
        ax.set_title("Firing Rate Across Time (10 ms bins)")
        ax.grid()

        # Add legend (if labels exist)
        ax.legend()

        # Save the plot in different formats
        formats = ['png']  # Modify formats as needed
        for frm in formats:
            save_path = os.path.join(self.fig_path, f"firing_rate_plot.{frm}")
            fig.savefig(save_path, format=frm)
            print(f"Saved plot as {save_path}")




        filename = "layer2_inh-0.gdf"
        file_path = os.path.join(self.data_path, filename)
        
        data = pd.read_csv(file_path, sep='\t',header=2)

        # Get first and last time points
        start_time = data["time_ms"].min()
        end_time = data["time_ms"].max()

        # Define bin size
        bin_size = 5  # ms

        # Create bins
        bins = np.arange(start_time, end_time + bin_size, bin_size)
        data["bin"] = pd.cut(data["time_ms"], bins, right=False, labels=np.arange(len(bins)-1))

        # Count unique neurons per bin
        firing_counts_inh = data.groupby("bin")["sender"].nunique().reset_index()
        firing_counts_inh.columns = ["Time Bin", "Unique Neuron Count"]

        # Convert bin indices to actual time values for plotting
        firing_counts_inh["Time (ms)"] = bins[firing_counts_inh["Time Bin"].astype(int)]
        



        ######################## Stimulus Decay Times ########################

        baseline_firing_rates = []
        time_above_threshold = []
        base_line_rate_sample = firing_counts[(firing_counts["Time (ms)"] >= 0.0) & (firing_counts["Time (ms)"] < 1000.0)]["Unique Neuron Count"].mean()
        # Loop through each stimulus event
        for t_begin, t_end in self.stimulus_time_On:
            # Get the firing rate 100ms before stimulus onset
            pre_stimulus_bins = firing_counts[
                (firing_counts["Time (ms)"] >= t_begin - 100) & (firing_counts["Time (ms)"] < t_begin)
            ]
            
            # Compute baseline firing rate
            baseline_firing_rate = pre_stimulus_bins["Unique Neuron Count"].mean()
            baseline_firing_rates.append(baseline_firing_rate)

            # Define threshold as a fraction of baseline (e.g., 50%)
            threshold = 1.5 * base_line_rate_sample  

            # Get firing rate after stimulus offset
            post_stimulus_bins = firing_counts[firing_counts["Time (ms)"] > t_end]

            # Find the first time bin where the firing rate goes above the threshold
            below_threshold = post_stimulus_bins[post_stimulus_bins["Unique Neuron Count"] < threshold]

            if not below_threshold.empty:
                first_time_above = below_threshold["Time (ms)"].iloc[0]
                duration_above = first_time_above - t_end
                time_above_threshold.append(duration_above)
            else:
                time_above_threshold.append(None)  # No increase detected

        print("Baseline Firing Rates (100ms before stimulus):", baseline_firing_rates)
        print("Baseline Firing Rates (first 1000ms):", base_line_rate_sample)
        print("Time above threshold after stimulus OFF:", time_above_threshold)


        ########################### Response Variability ##################################

        neuron_firing_rates = {}
        num_stimuli = len(self.stimulus_time_On)
        # Loop through each stimulus presentation
        for t_begin, t_end in self.stimulus_time_On:
            # Extract spikes during the stimulus period
            stim_period_data = data[(data["time_ms"] >= t_begin) & (data["time_ms"] < t_end)]
            
            # Count spikes per neuron
            neuron_spike_counts = stim_period_data.groupby("sender")["time_ms"].count()
            
            # Store firing rates for each neuron
            for neuron_id, spike_count in neuron_spike_counts.items():
                if neuron_id not in neuron_firing_rates:
                    neuron_firing_rates[neuron_id] = []
                neuron_firing_rates[neuron_id].append(spike_count * 1000 / (t_end - t_begin))  # Normalize by stimulus duration
        
        for neuron_id in neuron_firing_rates:
            while len(neuron_firing_rates[neuron_id]) < num_stimuli:
                neuron_firing_rates[neuron_id].append(0)
        # Compute variance across stimulus repetitions for each neuron
        neuron_variances = {neuron: np.sqrt(np.var(firing_rates)) for neuron, firing_rates in neuron_firing_rates.items()}

        # Compute overall response variability
        response_variability = np.mean(list(neuron_variances.values()))

        print("Response Variability (mean STD of firing rate across stimuli):", response_variability)


        # Compute standard deviation for each neuron
        neuron_std_devs = {neuron: np.sqrt(np.var(firing_rates)) for neuron, firing_rates in neuron_firing_rates.items()}

        # Convert to a list for plotting
        all_std_devs = list(neuron_std_devs.values())

        # Create histogram and KDE plot
        plt.figure(figsize=(8, 5))
        sns.histplot(all_std_devs, bins=30, kde=True, color='blue', alpha=0.6)

        # Labels and title
        plt.xlabel("Standard Deviation of Firing Rate (Hz)")
        plt.ylabel("Number of Neurons")
        plt.title("Distribution of Firing Rate Variability Across Neurons")

        save_path = os.path.join(self.fig_path, f"STD_dist_stimulus.png")
        plt.savefig(save_path, format='png')




        # Flatten all firing rates into a single list (across all neurons and stimuli)
        all_firing_rates = [rate for rates in neuron_firing_rates.values() for rate in rates]

        # Create a histogram and KDE plot
        plt.figure(figsize=(8, 5))
        sns.histplot(all_firing_rates, bins=30, kde=True, color='blue', alpha=0.6)

        # Labels and title
        plt.xlabel("Firing Rate (Hz)")
        plt.ylabel("Number of Neurons")
        plt.title("Distribution of Firing Rates Among Neurons")

        save_path = os.path.join(self.fig_path, f"dist_rate_stimulus.png")
        plt.savefig(save_path, format='png')


        ######################Analysis of Oscillations in the signal#############################


        ###in the stimulus
        if len(self.stimulus_time_On)> 0: 
            stimulus_on_firing_rates = []

            for t_begin, t_end in self.stimulus_time_On:
                stimulus_period_data = firing_counts[(firing_counts["Time (ms)"] >= t_begin) & 
                                                    (firing_counts["Time (ms)"] < t_end)]
                stimulus_on_firing_rates.extend(stimulus_period_data["Unique Neuron Count"].values)

            stimulus_on_firing_rates = np.array(stimulus_on_firing_rates)

            # Detrend the data by removing the mean (removing DC component)
            stimulus_on_firing_rates_detrended = stimulus_on_firing_rates - np.mean(stimulus_on_firing_rates)

            # Apply a window function to reduce spectral leakage (e.g., Hanning window)
            window = np.hanning(len(stimulus_on_firing_rates_detrended))
            stimulus_on_firing_rates_windowed = stimulus_on_firing_rates_detrended * window

            # FFT computation
            N = len(stimulus_on_firing_rates_windowed)  # Number of samples
            T = bin_size / 1000  # Time between samples in seconds (convert ms to seconds)
            x = np.linspace(0.0, N * T, N, endpoint=False)  # Time vector (in seconds)

            yf = fft(stimulus_on_firing_rates_windowed)  # FFT of the firing rate
            xf = fftfreq(N, T)  # Frequencies corresponding to FFT values

            # Compute the power spectrum (magnitude of FFT)
            power_spectrum = 2.0 / N * np.abs(yf[:N // 2])
            frequencies = xf[:N // 2]  # Frequencies are only positive

            # Plot the Power Spectrum for stimulus-on period in log-log scale
            plt.figure(figsize=(10, 6))
            plt.plot(frequencies, power_spectrum, color='blue')

            # Adding a log-log plot for better visualizing oscillations
            plt.figure(figsize=(10, 6))
            plt.loglog(frequencies, power_spectrum, color='blue', label="Power Spectrum")

            # Fit a power law on the log-log scale (optional)
            from scipy.stats import linregress
            log_freqs = np.log10(frequencies[1:])  # log of frequencies
            log_power = np.log10(power_spectrum[1:])  # log of power spectrum

            # Perform linear regression on the log-log scale (find the slope, which corresponds to the power law exponent)
            slope, intercept, r_value, p_value, std_err = linregress(log_freqs, log_power)
            plt.plot(frequencies[1:], 10**(intercept) * frequencies[1:]**slope, 'r--', label=f'Fit: slope = {slope:.2f}')

            # Labels and plot settings
            plt.title("Power Spectrum of Firing Rate (During Stimulus On) - Log-Log Plot")
            plt.xlabel("Frequency (Hz)")
            plt.ylabel("Power")
            plt.grid(True)
            plt.legend()

            # Focus on a specific range of frequencies (optional)
            plt.xlim(1, 100)  # Adjust x-axis range as needed

            # Show the plot
            plt.show()

            # Save the plot
            save_path = os.path.join(self.fig_path, f"power_spectrum_stimulus_loglog.png")
            plt.savefig(save_path, format='png')

            # Print the fitted power law exponent (optional)
            print(f"Fitted power-law exponent (slope): {slope:.2f}")
                    
            
            autocorr = signal.correlate(stimulus_on_firing_rates_detrended, stimulus_on_firing_rates_detrended, mode='full')
            autocorr = autocorr[autocorr.size // 2:]  # Take the non-negative part of the autocorrelation
            plt.figure(figsize=(10, 6))
            plt.plot(autocorr)
            plt.title("Autocorrelation of Firing Rate (During Stimulus On)")
            plt.xlabel("Lag (ms)")
            plt.ylabel("Autocorrelation")
            plt.grid(True)
            plt.show()
            save_path = os.path.join(self.fig_path, f"auto_correlation.png")
            plt.savefig(save_path, format='png')        
            
            
        
        
        
        
        
        
        
        
        ############# REST

        if len(self.stimulus_time_On)> 0: 
            first_stimulus_on_time = self.stimulus_time_On[0][0]

            # Extract firing rates during the rest period (0 to first stimulus-on time)
            rest_period_data = firing_counts[(firing_counts["Time (ms)"] >= 0) & 
                                                (firing_counts["Time (ms)"] < first_stimulus_on_time)]

            # Collect the firing rates during the rest period
            rest_period_firing_rates = rest_period_data["Unique Neuron Count"].values

            # Convert the list into a numpy array
            rest_period_firing_rates = np.array(rest_period_firing_rates)

            # Perform FFT on the rest period firing rates
            # Detrend the data by removing the mean (removing DC component)
            rest_period_firing_rates_detrended = rest_period_firing_rates - np.mean(rest_period_firing_rates)

            # FFT computation
            N_rest = len(rest_period_firing_rates_detrended)  # Number of samples in the rest period
            x_rest = np.linspace(0.0, N_rest * T, N_rest, endpoint=False)  # Time vector for rest period
            yf_rest = fft(rest_period_firing_rates_detrended)  # FFT of the rest period firing rate
            xf_rest = fftfreq(N_rest, T)  # Frequencies corresponding to FFT values

            # Compute the power spectrum (magnitude of FFT)
            power_spectrum_rest = 2.0 / N_rest * np.abs(yf_rest[:N_rest // 2])
            frequencies_rest = xf_rest[:N_rest // 2]  # Frequencies are only positive

            # Plot the Power Spectrum for rest period
            plt.figure(figsize=(10, 6))
            plt.plot(frequencies_rest, power_spectrum_rest, color='green', label="Rest Period")
            plt.title("Power Spectrum of Firing Rate (Rest Period)")
            plt.xlabel("Frequency (Hz)")
            plt.ylabel("Power")
            plt.grid(True)

            # Focus on a specific range of frequencies (optional)
            plt.xlim(0, 100)  # Adjust x-axis range as needed
            plt.legend()

            # Show the plot
            plt.show()
            save_path = os.path.join(self.fig_path, f"power_spectrum_rest.png")
            plt.savefig(save_path, format='png')



            frequencies_nonzero = frequencies_rest[1:]
            power_spectrum_nonzero = power_spectrum_rest[1:]

            # Perform a curve fit (power law fit) in log-log space
            log_frequencies = np.log(frequencies_nonzero)
            log_power_spectrum = np.log(power_spectrum_nonzero)

            # Perform a curve fit (power law fit)
            # Take the logarithm of frequencies and power spectrum
            log_frequencies = np.log(frequencies_nonzero)
            log_power_spectrum = np.log(power_spectrum_nonzero)

            # Fit a line to the log-log data (linear regression)
            slope, intercept, r_value, p_value, std_err = linregress(log_frequencies, log_power_spectrum)

            # Plot the original power spectrum and the fitted power law on a log-log scale
            plt.figure(figsize=(10, 6))
            plt.loglog(frequencies_nonzero, power_spectrum_nonzero, label="Power Spectrum", color='blue')

            # Plot the fitted power-law decay
            plt.loglog(frequencies_nonzero, np.exp(intercept) * frequencies_nonzero**slope, 'r--', label=f"Fit: $1/f^{{{slope:.2f}}}$")

            # Add legend and labels
            plt.legend()
            plt.xlabel("Frequency (Hz)")
            plt.ylabel("Power")
            plt.title("Power Spectrum with Power-Law Fit (Log-Log Scale)")
            plt.grid(True)

            # Show the plot
            plt.show()

            # Save the plot
            save_path = os.path.join(self.fig_path, f"power_spectrum_rest_1f_decay_loglog_refined.png")
            plt.savefig(save_path, format='png')

            # Print the fitted alpha value (decay exponent)
            print(f"Fitted power-law exponent (alpha) for rest period: {slope:.2f}")


        ###############################PLOT The RATES ###############################

        fig, ax = plt.subplots(figsize=(10, 5))

        # Plot firing rate for inhibitory and general neurons
        ax.plot(firing_counts_inh["Time (ms)"], firing_counts_inh["Unique Neuron Count"], marker='o', linestyle='-', label="Inhibitory Neurons")
        ax.plot(firing_counts["Time (ms)"], firing_counts["Unique Neuron Count"], marker='o', linestyle=':', color='red', label="All Neurons")

        # Add vertical lines at the beginning and end of each stimulus-on period
        stim_start_added = False
        stim_end_added = False

        for t_begin, t_end in self.stimulus_time_On:
            ax.axvline(t_begin, color='r', linestyle='--', linewidth=1.5, label="Stimulus Start" if not stim_start_added else "")
            ax.axvline(t_end, color='g', linestyle='--', linewidth=1.5, label="Stimulus End" if not stim_end_added else "")
            stim_start_added = True
            stim_end_added = True

        # Labels, title, and grid
        ax.set_xlabel("Time (ms)")
        ax.set_ylabel("Number of Unique Neurons Spiking")
        ax.set_title("Firing Rate Across Time (10 ms bins)")
        ax.grid()

        # Add legend to the plot
        ax.legend()

        # Save the plot in different formats





    def plot_rates_of_chain(self):
        
        chain_file = os.path.join(self.data_path, 'chain_ids.dat')
        chain_ids_exist = os.path.exists(chain_file)
        
        if chain_ids_exist:
            # Get the chain ids
            self.chain_data = pd.read_csv(chain_file, sep='\t')
            self.pre_ids_unique = np.unique(self.chain_data.iloc[:, 3].to_numpy())
            self.post_ids_unique = np.unique(self.chain_data.iloc[:, 4].to_numpy())
            new_elements = np.setdiff1d(self.post_ids_unique, self.pre_ids_unique)
            self.chain_ids = np.concatenate((self.pre_ids_unique, new_elements))
            self.chain_ids = np.sort(self.chain_ids)

        # Get the trial time windows for rest and non-rest periods
        self.trial_type = np.array(self.trial_type)
        index_rest = np.where(self.trial_type == "rest")[0]
        index_non_rest = np.where(self.trial_type != "rest")[0]  # Non-rest periods
        rest_periods = []
        non_rest_periods = []
        rest_total_period = 0.0
        non_rest_total_period = 0.0

        for i in index_rest:
            rest_periods.extend([self.t_inits[i], self.t_inits[i] + self.max_tr_dur[i]])
            rest_total_period += self.max_tr_dur[i]
        for i in index_non_rest:
            non_rest_periods.extend([self.t_inits[i], self.t_inits[i] + self.max_tr_dur[i]])
            non_rest_total_period += self.max_tr_dur[i]

        # Get the location of the neurons
        self.l2_fields = pd.read_csv(os.path.join(self.data_path, 'layer2ID_pos.dat'), sep='\t')
        self.l2_locs = self.l2_fields.to_numpy()[:, 1:]
        self.all_layer_ids = self.l2_fields.id.values
        min_layer2_id = np.min(self.all_layer_ids)
        x_layer2 = self.l2_locs[:, 0]
        y_layer2 = self.l2_locs[:, 1]

        # Get the data for rate of neurons
        filename = "layer2-0.gdf"
        file_path = os.path.join(self.data_path, filename)
        data = pd.read_csv(file_path, sep='\t', header=2)

        # Filter data within rest periods
        rest_data = data[np.logical_or.reduce([(data["time_ms"] >= rest_periods[i]) & (data["time_ms"] <= rest_periods[i+1]) for i in range(0, len(rest_periods), 2)])]

        # Filter data within non-rest periods
        non_rest_data = data[np.logical_or.reduce([(data["time_ms"] >= non_rest_periods[i]) & (data["time_ms"] <= non_rest_periods[i+1]) for i in range(0, len(non_rest_periods), 2)])]

        # Compute average firing rate for each neuron in layer 2 and sort by ascending neuron ID for rest periods
        rest_firing_rates = rest_data.groupby("sender").size().reindex(self.all_layer_ids, fill_value=0) / (rest_total_period / 1000)
        rest_firing_rates = rest_firing_rates.sort_index()

        # Compute average firing rate for each neuron in layer 2 and sort by ascending neuron ID for non-rest periods
        non_rest_firing_rates = non_rest_data.groupby("sender").size().reindex(self.all_layer_ids, fill_value=0) / (non_rest_total_period / 1000)
        non_rest_firing_rates = non_rest_firing_rates.sort_index()

        # Plot heatmap for rest periods
        plt.figure(figsize=(8, 6))
        scatter = plt.scatter(x_layer2, y_layer2, c=rest_firing_rates, cmap='viridis', edgecolors='k', s=50)
        plt.colorbar(scatter, label="Average Firing Rate (Hz)")
        plt.xlabel("X Position")
        plt.ylabel("Y Position")
        plt.title("Average Neuron Firing Rate in Layer 2 During Rest Periods")

        # Mark chain neurons in the heatmap for rest periods
        if chain_ids_exist:
            chain_indices = np.isin(self.all_layer_ids, self.chain_ids)
            plt.scatter(x_layer2[chain_indices], y_layer2[chain_indices], edgecolors='red', facecolors='none', s=80, linewidth=1.5, label="Chain Neurons")

        save_path = os.path.join(self.fig_path, f"Heat_Map_Rate_Rest.png")
        plt.savefig(save_path, format='png')
        plt.legend()

        # Plot heatmap for non-rest periods
        plt.figure(figsize=(8, 6))
        scatter = plt.scatter(x_layer2, y_layer2, c=non_rest_firing_rates, cmap='viridis', edgecolors='k', s=50)
        plt.colorbar(scatter, label="Average Firing Rate (Hz)")
        plt.xlabel("X Position")
        plt.ylabel("Y Position")
        plt.title("Average Neuron Firing Rate in Layer 2 During Non-Rest Periods")

        # Mark chain neurons in the heatmap for non-rest periods
        if chain_ids_exist:
            plt.scatter(x_layer2[chain_indices], y_layer2[chain_indices], edgecolors='red', facecolors='none', s=80, linewidth=1.5, label="Chain Neurons")

        save_path = os.path.join(self.fig_path, f"Heat_Map_Rate_Non_Rest.png")
        plt.savefig(save_path, format='png')
        plt.legend()

        # Define bin size and create bins for both rest and non-rest periods

        
        bin_size = 5  # ms
        start_time = data["time_ms"].min()
        end_time = data["time_ms"].max()
        bins = np.arange(start_time, end_time + bin_size, bin_size)
        data["bin"] = pd.cut(data["time_ms"], bins, right=False, labels=np.arange(len(bins)-1))

        # Count unique neurons per bin
        firing_counts = data.groupby("bin")["sender"].nunique().reset_index()
        firing_counts.columns = ["Time Bin", "Unique Neuron Count"]

        # Filter the data to include only neurons in the chain (assuming self.chain_ids is available)
        if chain_ids_exist:
            chain_data = data[data["sender"].isin(self.chain_ids)]

        # Plot firing rate and chain neuron activity for both rest and non-rest periods
        fig, ax = plt.subplots(2, 1, figsize=(10, 6), sharex=True)

        if chain_ids_exist:
            # Scatter plot of neurons in the chain (aligned with time bins)
            ax[0].scatter(chain_data["time_ms"], chain_data["sender"], s=5, color='red', label="Chain Neurons")
            ax[0].set_ylabel("Neuron Index")
            ax[0].set_title("Neurons in the Chain over Time")
            ax[0].legend()

        # Plot Population firing rate (aligned with time bins)
        # To align with the time bins, we need to make sure that firing_counts' time bins are plotted against time in ms
        # Convert "Time Bin" to integer type for proper arithmetic operations
        firing_counts["Time Bin"] = firing_counts["Time Bin"].astype(int)

        # Now you can safely multiply by bin_size and add start_time
        ax[1].plot(firing_counts["Time Bin"] * bin_size + start_time, firing_counts["Unique Neuron Count"], color='black', label="Instantaneous Population Rate")        
        ax[1].set_xlabel("Time (ms)")
        ax[1].set_ylabel("Unique Neuron Count")
        ax[1].set_title("Population Instantaneous Rate (Bin size = 5 ms)")
        ax[1].legend()

        plt.tight_layout()
        save_path = os.path.join(self.fig_path, f"chain_scatter__Non_Rest.png")
        plt.savefig(save_path, format='png')
        plt.show()


    def plot_average_voltage(self):

        # IN CASE OF ON-OFF Stimulus it plots the average of activities and currents at different radii

        filename = "layer2_voltmeter_data-0.dat"
        filename_center = "layer2_center_voltmeter_data-0.dat"
        self.file_path = os.path.join(self.data_path, filename)
        self.file_path_center = os.path.join(self.data_path, filename_center)
        filename_inh = "layer2_inh_voltmeter_data-0.dat"
        self.file_path_inh = os.path.join(self.data_path, filename_inh)


    # Check if the file exists
        if not os.path.exists(self.file_path):
            print(f"File {self.file_path} not found.")
            return

        # Load the CSV file


    # Load the CSV files with tab-separated values, skipping the first two rows (metadata)
        data = pd.read_csv(self.file_path, sep='\t', header=2)  # Skip metadata and header rows
        data_center = pd.read_csv(self.file_path_center, sep='\t', header=2)
        data_inh = pd.read_csv(self.file_path_inh, sep='\t', header=2)

        # Ensure that columns are numeric and handle errors where necessary
        data = data.apply(pd.to_numeric, errors='coerce')
        data_center = data_center.apply(pd.to_numeric, errors='coerce')
        data_inh = data_inh.apply(pd.to_numeric, errors='coerce')
        # Extract the time and voltage data
        time = data.iloc[:, 1].astype(float)  # Column 1 is time_ms (converted to float)
        voltage = data.iloc[:, 2].astype(float)   # Column 2 is V_m (voltage, converted to float)
        senders = data.iloc[:, 0].astype(int)   # Column 0 is sender (converted to integer)
        
        time_center = data_center.iloc[:, 1].astype(float)
        voltage_center = data_center.iloc[:, 2].astype(float)
        
        time_inh = data_inh.iloc[:, 1].astype(float)
        voltage_inh = data_inh.iloc[:, 2].astype(float)
        senders_inh = data_inh.iloc[:, 0].astype(int)

        # Plot voltage trace for each neuron if there are multiple
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(time_center, voltage_center, label="Membrane Potential (mV)", color='r')
        ax.set_xlabel("Time (ms)")
        ax.set_ylabel("Membrane Potential (mV)")
        ax.set_title("center neuron voltage")
        ax.legend()

        # Save the plot in different formats
        formats = ['png']  # Modify formats as needed
        for frm in formats:
            save_path = os.path.join(self.fig_path, f"voltage_trace_center.{frm}")
            fig.savefig(save_path, format=frm)
            print(f"Saved plot as {save_path}")

       # plt.show()
        #plt.close(fig)



       # Radii array (used for naming files dynamically)
        radii = [0.1, 0.2, 0.4, 0.5,0.6]

        for i, radius in enumerate(radii, start=1):
            index_str = f"{i:02d}"  # Create a two-digit index (e.g., 01, 02)

            # Dynamically construct file paths for each radius
            filename_mm_exc = f"multimeter_Exc{index_str}-0.dat"
            self.file_path_exc = os.path.join(self.data_path, filename_mm_exc)

            filename_mm_inh = f"multimeter_Inh{index_str}-0.dat"
            self.file_path_inh = os.path.join(self.data_path, filename_mm_inh)

            filename_spike_exc = f"Exc{index_str}-0.dat"
            self.file_path_exc_spike = os.path.join(self.data_path, filename_spike_exc)

            filename_spike_inh = f"Inh{index_str}-0.dat"
            self.file_path_inh_spike = os.path.join(self.data_path, filename_spike_inh)

            # Read multimeter data
            data_exc_mm = pd.read_csv(self.file_path_exc, sep='\t', header=2)  # Skip metadata and header rows
            data_inh_mm = pd.read_csv(self.file_path_inh, sep='\t', header=2)

            # Read spike data
            data_exc_spike = pd.read_csv(self.file_path_exc_spike, sep='\t', header=2)
            data_inh_spike = pd.read_csv(self.file_path_inh_spike, sep='\t', header=2)

            # Group by time and calculate averages
            avg_exc = data_exc_mm.groupby("time_ms")[["V_m", "g_ex", "g_in"]].mean().reset_index()
            avg_inh = data_inh_mm.groupby("time_ms")[["V_m", "g_ex", "g_in"]].mean().reset_index()

            # Extract spike times
            spike_times_exc = data_exc_spike["time_ms"]
            spike_times_inh = data_inh_spike["time_ms"]

            # Determine the maximum time for consistent x-axis scaling
            max_time = max(avg_exc["time_ms"].max(), avg_inh["time_ms"].max(), spike_times_exc.max(), spike_times_inh.max())

            # Create plots
            fig, axs = plt.subplots(4, 2, figsize=(14, 12))  # 4 rows, 2 columns

            # Excitatory averages
            axs[0, 0].plot(avg_exc["time_ms"], avg_exc["V_m"], label="V_m (Exc)", color="blue")
            axs[0, 0].set_title(f"Excitatory: V_m vs Time (Radius {radius})")
            axs[0, 0].set_xlabel("Time (ms)")
            axs[0, 0].set_ylabel("V_m (mV)")
            axs[0, 0].legend()

            axs[1, 0].plot(avg_exc["time_ms"], avg_exc["g_ex"], label="g_ex (Exc)", color="green")
            axs[1, 0].set_title(f"Excitatory: g_ex vs Time (Radius {radius})")
            axs[1, 0].set_xlabel("Time (ms)")
            axs[1, 0].set_ylabel("g_ex")
            axs[1, 0].legend()

            axs[2, 0].plot(avg_exc["time_ms"], avg_exc["g_in"], label="g_in (Exc)", color="orange")
            axs[2, 0].set_title(f"Excitatory: g_in vs Time (Radius {radius})")
            axs[2, 0].set_xlabel("Time (ms)")
            axs[2, 0].set_ylabel("g_in")
            axs[2, 0].legend()

            # Inhibitory averages
            axs[0, 1].plot(avg_inh["time_ms"], avg_inh["V_m"], label="V_m (Inh)", color="red")
            axs[0, 1].set_title(f"Inhibitory: V_m vs Time (Radius {radius})")
            axs[0, 1].set_xlabel("Time (ms)")
            axs[0, 1].set_ylabel("V_m (mV)")
            axs[0, 1].legend()

            axs[1, 1].plot(avg_inh["time_ms"], avg_inh["g_ex"], label="g_ex (Inh)", color="purple")
            axs[1, 1].set_title(f"Inhibitory: g_ex vs Time (Radius {radius})")
            axs[1, 1].set_xlabel("Time (ms)")
            axs[1, 1].set_ylabel("g_ex")
            axs[1, 1].legend()

            axs[2, 1].plot(avg_inh["time_ms"], avg_inh["g_in"], label="g_in (Inh)", color="brown")
            axs[2, 1].set_title(f"Inhibitory: g_in vs Time (Radius {radius})")
            axs[2, 1].set_xlabel("Time (ms)")
            axs[2, 1].set_ylabel("g_in")
            axs[2, 1].legend()

            # Spike times
            axs[3, 0].scatter(spike_times_exc, [1] * len(spike_times_exc), color="black", s=2, label="Exc Spike Times")
            axs[3, 0].set_title(f"Excitatory Spike Times (Radius {radius})")
            axs[3, 0].set_xlabel("Time (ms)")
            axs[3, 0].set_ylabel("Spike Events")
            axs[3, 0].set_xlim(0, max_time)
            axs[3, 0].legend()

            axs[3, 1].scatter(spike_times_inh, [1] * len(spike_times_inh), color="black", s=2, label="Inh Spike Times")
            axs[3, 1].set_title(f"Inhibitory Spike Times (Radius {radius})")
            axs[3, 1].set_xlabel("Time (ms)")
            axs[3, 1].set_ylabel("Spike Events")
            axs[3, 1].set_xlim(0, max_time)
            axs[3, 1].legend()

            # Adjust layout
            plt.tight_layout()

            # Save the plot for the current radius
            formats = ['png']  # Modify formats as needed
            for frm in formats:
                save_path = os.path.join(self.fig_path, f"inh_exc_radius_{index_str}.{frm}")
                fig.savefig(save_path, format=frm)
                print(f"Saved plot for radius {radius} as {save_path}")

            plt.close(fig)


    def burst_trajectories(self):

        filename_spikes = "layer2-0.gdf"
        filename_pos = "layer2ID_pos.dat"
        self.file_path_spikes = os.path.join(self.data_path, filename_spikes)
        self.file_path_pos = os.path.join(self.data_path, filename_pos)
    # Check if the file exists
        if not os.path.exists(self.file_path_spikes):
            print(f"File {self.file_path_spikes} not found.")
            return

        data_spikes = pd.read_csv(self.file_path_spikes, sep='\t', skiprows=2, header=None, names=["sender", "time_ms"])
        data_pos = pd.read_csv(self.file_path_pos, sep='\t', skiprows=2, header=None, 
                            names=["id", "x", "y", "TauxLamBox", "TauyKapBoy", "rep_type", "max_fr"])

        # Define bin size
        bin_size = 2.0
        data_spikes["time_ms"] = pd.to_numeric(data_spikes["time_ms"], errors='coerce')
        data_spikes = data_spikes.dropna(subset=["time_ms"])

        # Convert IDs and positions (x, y) to numeric
        data_pos["id"] = pd.to_numeric(data_pos["id"], errors='coerce')
        data_pos["x"] = pd.to_numeric(data_pos["x"], errors='coerce')
        data_pos["y"] = pd.to_numeric(data_pos["y"], errors='coerce')

        # Drop any rows with NaN values in id, x, or y
        data_pos = data_pos.dropna(subset=["id", "x", "y"])

        # Ensure IDs in spikes data are numeric too
        data_spikes["sender"] = pd.to_numeric(data_spikes["sender"], errors='coerce')

        # Drop any rows with NaN values in sender
        data_spikes = data_spikes.dropna(subset=["sender"])



        # Step 1: Bin the time data
        #min_time = data_spikes["time_ms"].min()
        #max_time = data_spikes["time_ms"].max()
        #bins = np.arange(min_time, max_time + bin_size, bin_size)
        #data_spikes["time_bin"] = pd.cut(data_spikes["time_ms"], bins, right=False)
        rest_intervals = [
            (self.t_inits[i], self.t_inits[i] + self.max_tr_dur[i])
            for i in range(len(self.trial_type))
            if self.trial_type[i] == "rest"
        ]

        all_bins = []

        for start, end in rest_intervals:
            bins = np.arange(start, end + bin_size, bin_size)  # Generate bins within rest period
            all_bins.append(bins)

        all_bins = np.concatenate(all_bins)

        #data_spikes["time_bin"] = np.digitize(data_spikes["time_ms"], all_bins)
        data_spikes["time_bin"] = pd.cut(data_spikes["time_ms"], all_bins, right=False, duplicates='drop')

        # Group by bins and check for empty bins
        grouped_bins = data_spikes.groupby("time_bin")
        non_empty_bins = [bin for bin, group in grouped_bins if not group.empty]
        empty_bins = [bin for bin, group in grouped_bins if group.empty]
        #print('empty_bins',empty_bins)
        # Step 2: Extract bursts as continuous non-empty bins
        burst_indices = []
        current_burst = []

        for i in range(len(non_empty_bins)):
            if i == 0 or non_empty_bins[i - 1].right == non_empty_bins[i].left:
                current_burst.append(non_empty_bins[i])
            else:
                burst_indices.append(current_burst)
                current_burst = [non_empty_bins[i]]
        if current_burst:
            burst_indices.append(current_burst)
        
        # Convert bins back to their time ranges for bursts
        bursts = [[(bin.left, bin.right) for bin in burst] for burst in burst_indices]
        #print('burst',bursts)
        # Step 3: Process each burst and calculate average coordinates
        burst_trajectories = []
        burst_number_spikes = []
        burst_durations = []

        for burst in bursts:
            # Extract the start and end time of the burst range
            start_time = burst[0][0]  # First tuple's first value (start of burst)
            end_time = burst[-1][1]   # Last tuple's second value (end of burst)
            
            # Find the relevant spikes for the current burst using time_bin
            burst_times = data_spikes[(data_spikes["time_ms"] >= start_time) & (data_spikes["time_ms"] < end_time)]
            
            burst_durations.append(end_time -start_time)
            burst_number_spikes.append(burst_times.shape[0])
            # Calculate the bins within the burst range (binning the time values)
            burst_bins = np.arange(start_time, end_time + bin_size, bin_size)  # Make sure to cover the end_time too
            

           # print(f"Burst {burst}:")
           # print(f"  Start time: {start_time}, End time: {end_time}")
          #  print(f"  Number of spikes in this burst: {len(burst_times)}")
           # print(f"  Time bins: {burst_bins}")
            burst_times["burst_bin"] = pd.cut(burst_times["time_ms"], burst_bins, right=False)
            grouped_burst = burst_times.groupby("burst_bin")
            
            avg_x_y = []
            for bin, group in grouped_burst:
                if not group.empty:
                    neuron_ids = group["sender"]
                    avg_x = data_pos[data_pos["id"].isin(neuron_ids)]["x"].mean()
                    avg_y = data_pos[data_pos["id"].isin(neuron_ids)]["y"].mean()
                    avg_x_y.append((avg_x, avg_y))
            if burst_times.shape[0] >2:
                burst_trajectories.append(avg_x_y)



        self.burst_histogram(burst_durations,burst_number_spikes)
        self.calculate_burst_stats(burst_trajectories)    

        max_subplots_per_figure = 10  # Maximum number of subplots per figure
        num_bursts = len(burst_trajectories)
        num_figures = (num_bursts + max_subplots_per_figure - 1) // max_subplots_per_figure  # Calculate number of figures needed

        for fig_idx in range(num_figures):
            # Determine the bursts to plot in this figure
            start_idx = fig_idx * max_subplots_per_figure
            end_idx = min(start_idx + max_subplots_per_figure, num_bursts)
            bursts_to_plot = burst_trajectories[start_idx:end_idx]
            
            # Number of subplots in the current figure
            num_subplots = len(bursts_to_plot)
            m = int(np.ceil(np.sqrt(num_subplots)))  # Rows
            n = int(np.ceil(num_subplots / m))      # Columns
            
            fig, axes = plt.subplots(m, n, figsize=(12, 8))
            axes = np.array(axes).flatten()  # Flatten for consistent indexing
            
            # Plot each burst in the respective subplot
            for i, trajectory in enumerate(bursts_to_plot):
                ax = axes[i]
                if trajectory and len(trajectory) > 1:  # Skip empty bursts
                    x_vals, y_vals = zip(*trajectory)
                    
                    # Plot arrows between consecutive points in the trajectory
                    for j in range(len(trajectory) - 1):
                        start_x, start_y = trajectory[j]
                        end_x, end_y = trajectory[j + 1]
                        
                        ax.annotate('', xy=(end_x, end_y), xytext=(start_x, start_y),
                                    arrowprops=dict(facecolor='blue', edgecolor='blue', arrowstyle='->', lw=1))
                    
                    # Plot the points as well
                    ax.plot(x_vals, y_vals, marker='o', linestyle=' ', color='red', label=f"Burst {start_idx + i + 1}")
                    ax.set_title(f"Burst {start_idx + i + 1}")
                    ax.set_xlabel("X Coordinate")
                    ax.set_ylabel("Y Coordinate")
                    ax.grid(True)
                    ax.legend()
            
            # Hide unused subplots
            for i in range(num_subplots, len(axes)):
                axes[i].axis('off')

            plt.tight_layout()

            # Save the plot for the current figure
            formats = ['png']  # Modify formats as needed
            for frm in formats:
                save_path = os.path.join(self.fig_path, f"10ms_bursts_subplot_{fig_idx + 1}.{frm}")
                fig.savefig(save_path, format=frm)

            plt.close(fig)

    def burst_histogram(self,burst_durations,burst_number_spikes):


        # Find indices where burst_number_spikes > 1
        burst_durations = np.array(burst_durations, dtype=np.float64)  
        burst_sizes = np.array(burst_number_spikes, dtype=np.int32) 
        
        valid_indices = np.where(burst_sizes > 1)[0]

        # Filter the arrays
        filtered_burst_durations = burst_durations[valid_indices]
        filtered_burst_sizes = burst_sizes[valid_indices]

        print('burst_durations',filtered_burst_durations)
        print('burst_sizes', filtered_burst_sizes)

        fig, axes = plt.subplots(1, 2, figsize=(12, 6))

        # Plot histogram for burst durations
        axes[0].hist(filtered_burst_durations , bins=10, color='skyblue', edgecolor='black')
        axes[0].set_title('Histogram of Burst Durations')
        axes[0].set_xlabel('Duration (s)')
        axes[0].set_ylabel('Frequency')

        # Plot histogram for burst sizes
        axes[1].hist(filtered_burst_sizes, bins=10, color='lightgreen', edgecolor='black')
        axes[1].set_title('Histogram of Burst Sizes')
        axes[1].set_xlabel('Number of Spikes')
        axes[1].set_ylabel('Frequency')

        plt.tight_layout()
        #plt.show()
        formats = ['png']  
        for frm in formats:
            save_path = os.path.join(self.fig_path, f"histogram_burst_sizes")
            fig.savefig(save_path, format=frm)

        plt.close(fig)



        # Step 1: Create histogram to bin the data
        n_bins = 10  # You can adjust the number of bins as needed
        hist, bin_edges = np.histogram(filtered_burst_sizes, bins=n_bins, density=True)

        # Calculate the midpoints of each bin
        bin_midpoints = 0.5 * (bin_edges[1:] + bin_edges[:-1])

        # Step 2: Fit a Power-Law Distribution
        fit_powerlaw = powerlaw.Fit(filtered_burst_sizes)
        alpha = fit_powerlaw.alpha  # Power-law exponent
        xmin = fit_powerlaw.xmin  # Threshold where power-law behavior starts


        duration_fit_powerlaw = powerlaw.Fit(filtered_burst_durations)
        duration_alpha = duration_fit_powerlaw.alpha  # Power-law exponent
        duration_xmin = duration_fit_powerlaw.xmin  # Threshold where power-law behavior starts
        print(f"Duration_Power-Law Exponent (alpha): {duration_alpha:.2f}")
        print(f"Duration_Power-Law xmin: {duration_xmin}")
        # Generate power-law fit line
        x_fit = np.linspace(xmin, max(filtered_burst_sizes), 100)
        y_fit = (x_fit / xmin) ** (-alpha + 1)  # Theoretical power-law distribution

        # Step 3: Plot P(S) vs S on a log-log scale with the power-law fit
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.scatter(bin_midpoints, hist, color='blue', label='Data', marker='o', alpha=0.6)

        # Plot power-law fit
        ax.plot(x_fit, y_fit * hist.max() / y_fit.max(), linestyle='--', color='red', 
                label=f'Power-Law Fit (α={alpha:.2f})')

        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlabel("Burst Size (S)")
        ax.set_ylabel("P(S)")
        ax.set_title("Burst Size Distribution (Log-Log Plot)")
        ax.legend()
        ax.grid(True, which="both", linestyle="--", linewidth=0.5)

        # Adjust plot limits for better visibility
        ax.set_xlim([min(filtered_burst_sizes) * 0.9, max(filtered_burst_sizes) * 1.1])
        ax.set_ylim([hist[hist > 0].min() * 0.9, hist.max() * 1.1])

        # Save log-log plot
        save_path = os.path.join(self.fig_path, "burst_size_loglog.png")
        fig.savefig(save_path, format='png')
        plt.close(fig)  # Close the figure to free memory

        # Step 4: Fit a Lognormal Distribution
        shape, loc, scale = lognorm.fit(filtered_burst_sizes, floc=0)
        lognormal_x = np.linspace(min(filtered_burst_sizes), max(filtered_burst_sizes), 100)
        lognormal_pdf = lognorm.pdf(lognormal_x, shape, loc, scale)

        # Step 5: Compare the fits
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.hist(filtered_burst_sizes, bins=20, density=True, alpha=0.6, label="Data Histogram", color="gray")
        ax.plot(lognormal_x, lognormal_pdf, label="Lognormal Fit", color="red", linestyle="--")
        fit_powerlaw.plot_pdf(ax=ax, color="blue", linestyle=":", label="Power-Law Fit")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Burst Size (S)")
        ax.set_ylabel("Probability Density")
        ax.legend()
        ax.set_title("Comparison of Power-Law and Log-Normal Fits")

        # Save comparison plot
        save_path = os.path.join(self.fig_path, "burst_size_fit_comparison.png")
        fig.savefig(save_path, format='png')
        plt.close(fig)  # Close the figure

        # Step 6: Evaluate Goodness-of-Fit
        R, p = fit_powerlaw.distribution_compare("power_law", "lognormal")  # Likelihood ratio test

        print(f"Power-Law Exponent (alpha): {alpha:.2f}")
        print(f"Power-Law xmin: {xmin}")
        print(f"Lognormal Fit Parameters: Shape={shape:.2f}, Scale={scale:.2f}")
        print(f"Likelihood Ratio (R): {R:.2f}, p-value: {p:.4f}")

        if p < 0.05:
            print("The log-normal model fits the data better than power-law.")
        else:
            print("The power-law model is a better fit.")







    def calculate_burst_stats(self, burst_trajectories):
        # Lists to store delta_x, delta_y, and distances relative to the first point
        all_deltas_x = []
        all_deltas_y = []
        all_distances = []
        num_bursts = 0
        bin_size = 2.0  # Time step in arbitrary units

        # Calculate deltas and distances relative to the first point for each burst
        for burst in burst_trajectories:
            if len(burst) < 5:
                continue  # Skip bursts with less than two points

            # Initialize temporary lists for this burst
            delta_x = []
            delta_y = []
            distance = []

            # Reference point is the first point in the burst
            x0, y0 = burst[0]

            # Calculate delta_x, delta_y, and distances from the first point
            for i in range(len(burst)):
                x, y = burst[i]
                dx = x - x0
                dy = y - y0
                dist = np.sqrt(dx**2 + dy**2)

                delta_x.append(dx)
                delta_y.append(dy)
                distance.append(dist)

            # Append to the overall lists
            all_deltas_x.append(delta_x)
            all_deltas_y.append(delta_y)
            all_distances.append(distance)
            num_bursts += 1
        #print(f'number_of_bursts{num_bursts}')
        # Get the maximum length of delta_x, delta_y, and distance lists
        #max_len = max((len(delta_x) for delta_x in all_deltas_x), default=0)
        
        max_lengths = sorted((len(delta_x) for delta_x in all_deltas_x), reverse=True)
        third_max_len = max_lengths[3] if len(max_lengths) > 1 else None  # Second greatest



        #print(f'max_len{max_len}')
        # Initialize arrays to store averages and variances
        avg_delta_x = []
        avg_delta_y = []
        avg_distance = []

        var_delta_x = []
        var_delta_y = []
        var_distance = []

        # Time array for plotting (index × bin_size)
        times = np.arange(third_max_len) * bin_size

        # Iterate over each index (from 0 to max_len - 1)
        for idx in range(third_max_len):
            # Lists to store valid values at this index across all bursts
            valid_deltas_x = []
            valid_deltas_y = []
            valid_distances = []

            # Collect values from all bursts that have enough points for this index
            for i in range(num_bursts):
                if idx < len(all_deltas_x[i]):  # If the current burst has a value at this index
                    valid_deltas_x.append(all_deltas_x[i][idx])
                    valid_deltas_y.append(all_deltas_y[i][idx])
                    valid_distances.append(all_distances[i][idx])
           # print(f'valid_deltas_x,{valid_deltas_x}')
            # If there are valid entries at this index, compute the average and variance
            if len(valid_deltas_x) > 0:
                avg_delta_x.append(np.mean(valid_deltas_x))
                avg_delta_y.append(np.mean(valid_deltas_y))
                avg_distance.append(np.mean(valid_distances))

                var_delta_x.append(np.var(valid_deltas_x))
                var_delta_y.append(np.var(valid_deltas_y))
                var_distance.append(np.var(valid_distances))
        #print(f'aavg_delta_x{avg_delta_x}')
        # Plot the results
        fig, axes = plt.subplots(4, 2, figsize=(12, 14))

        # Plot average delta_x
        axes[0, 0].plot(times[:len(avg_delta_x)], avg_delta_x, label='avg_delta_x', color='blue', marker='o')
        axes[0, 0].set_title('Average Delta X')
        axes[0, 0].set_xlabel('Time')
        axes[0, 0].set_ylabel('Average Delta X')
        axes[0, 0].grid(True)

        # Plot average delta_y
        axes[0, 1].plot(times[:len(avg_delta_y)], avg_delta_y, label='avg_delta_y', color='green', marker='o')
        axes[0, 1].set_title('Average Delta Y')
        axes[0, 1].set_xlabel('Time')
        axes[0, 1].set_ylabel('Average Delta Y')
        axes[0, 1].grid(True)

        # Plot average distance
        axes[1, 0].plot(times[:len(avg_distance)], avg_distance, label='avg_distance', color='red', marker='o')
        axes[1, 0].set_title('Average Distance')
        axes[1, 0].set_xlabel('Time')
        axes[1, 0].set_ylabel('Average Distance')
        axes[1, 0].grid(True)

        # Plot variance of delta_x
        axes[1, 1].plot(times[:len(var_delta_x)], var_delta_x, label='var_delta_x', color='blue', marker='x')
        axes[1, 1].set_title('Variance of Delta X')
        axes[1, 1].set_xlabel('Time')
        axes[1, 1].set_ylabel('Variance of Delta X')
        axes[1, 1].grid(True)

        # Plot variance of delta_y
        axes[2, 0].plot(times[:len(var_delta_y)], var_delta_y, label='var_delta_y', color='green', marker='x')
        axes[2, 0].set_title('Variance of Delta Y')
        axes[2, 0].set_xlabel('Time')
        axes[2, 0].set_ylabel('Variance of Delta Y')
        axes[2, 0].grid(True)

        # Plot variance of distance
        axes[2, 1].plot(times[:len(var_distance)], var_distance, label='var_distance', color='red', marker='x')
        axes[2, 1].set_title('Variance of Distance')
        axes[2, 1].set_xlabel('Time')
        axes[2, 1].set_ylabel('Variance of Distance')
        axes[2, 1].grid(True)

        # Plot log-log of distance vs time
        avg_distance = np.array(avg_distance)
        times = np.array(times)
        valid_indices = (avg_distance > 0) & (times[:len(avg_distance)] > 0)
        log_times = np.log(times[:len(avg_distance)][valid_indices])
        log_avg_distance = np.log(avg_distance[valid_indices])
       # log_times = np.log(times[:len(avg_distance)])  # Avoid log(0)
        #log_avg_distance = np.log(avg_distance)
        
        axes[3, 0].plot(log_times, log_avg_distance, label='log(distance) vs log(time)', color='purple', marker='o')
        if len(log_times )> 1:
            fit_co = np.polyfit(log_times, log_avg_distance, 1)
            slope = fit_co[0]
            axes[3, 0].plot(log_times, fit_co[0]  * log_times + fit_co[1], label=f'Fit: slope={slope:.2f}', color='red')  # Add fitted line

        n = len(log_times)
        if n > 10:  # Ensure enough data points
            start = n // 5  # Exclude first fifth
            end = n - n // 5  # Exclude last fifth
            trimmed_log_times = log_times[start:end]
            trimmed_log_avg_distance = log_avg_distance[start:end]

            if len(trimmed_log_times) > 1:
                fit_trimmed = np.polyfit(trimmed_log_times, trimmed_log_avg_distance, 1)
                slope_trimmed = fit_trimmed[0]
                axes[3, 0].plot(trimmed_log_times, fit_trimmed[0] * trimmed_log_times + fit_trimmed[1], 
                                label=f'Trimmed Fit: slope={slope_trimmed:.2f}', color='blue')

        n = len(log_times)
        if n > 5:  # Ensure enough data points
            start = 2  # Remove first two points
            end = n - (n // 3)  # Remove last third
            trimmed_log_times = log_times[start:end]
            trimmed_log_avg_distance = log_avg_distance[start:end]

            if len(trimmed_log_times) > 1:
                fit_trimmed = np.polyfit(trimmed_log_times, trimmed_log_avg_distance, 1)
                slope_trimmed = fit_trimmed[0]
                axes[3, 0].plot(trimmed_log_times, fit_trimmed[0] * trimmed_log_times + fit_trimmed[1], 
                                label=f'Trimmed Fit: slope={slope_trimmed:.2f}', color='black')




        axes[3, 0].set_title('Log(Distance) vs Log(Time)')
        axes[3, 0].set_xlabel('Log(Time)')
        axes[3, 0].set_ylabel('Log(Average Distance)')
        axes[3, 0].legend()  # Add legend for better understanding
        axes[3, 0].grid(True)

        # Hide the empty plot in the last row
        axes[3, 1].axis('off')

        # Adjust layout for better spacing
        plt.tight_layout()

        save_path = os.path.join(self.fig_path, f"bursts_stats_5ms.png")
        fig.savefig(save_path, format='png')

        plt.close()

        # Return results as a dictionary
        return {
            'avg_delta_x': np.array(avg_delta_x),
            'avg_delta_y': np.array(avg_delta_y),
            'avg_distance': np.array(avg_distance),
            'var_delta_x': np.array(var_delta_x),
            'var_delta_y': np.array(var_delta_y),
            'var_distance': np.array(var_distance)
        }
