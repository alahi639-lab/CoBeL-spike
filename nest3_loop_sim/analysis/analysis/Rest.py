#!/usr/bin/env python3

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from analysis import SpikefileNest
from .PlotHelper import add_goal_zone, add_obstacles, add_tmaze, add_all_goal_zones
from scipy.interpolate import griddata

class Rest():

    def __init__(self, data_path,fig_path):
        self.data_path= data_path
        

        self.fig_path = fig_path

        self.read_sim_data(data_path=data_path)
        self.layer2_firing()

    def read_sim_data(self, data_path='../network', sim_file='sim_params_separated.json', tr_file='trials_params.dat'):
        """
        """
        self.sim_file_path = os.path.join(data_path, sim_file)
        trial_data_path = os.path.join(data_path, tr_file)
        with open(self.sim_file_path, "r") as f:
            self.sim_dict = json.load(f)     
        with open('../network/env_params.json', 'r') as f:
            self.env_dict = json.load(f)
        with open(trial_data_path, 'r') as f:
            self.trial_data = pd.read_csv(f, sep='\t')
            
    # Read the gdf file
    def layer2_firing(self):
        
        filename = "layer2-0.gdf"
        file_path = os.path.join(self.data_path, filename)
        
        data = pd.read_csv(file_path, sep='\t',header=2)

        # Define the interval duration
        interval_duration = 20  # ms

        # Create a new column indicating the interval each row belongs to
        data["interval"] = (data["time_ms"] // interval_duration).astype(int)

        # Group by interval
        grouped = data.groupby("interval")

        # Initialize lists to store results
        total_firings_per_interval = []
        average_firing_rates_per_interval = []

        # Process each interval
        for interval, group in grouped:
            # Total number of firings in the interval
            total_firings = len(group)
            total_firings_per_interval.append((interval, total_firings))
            
            # Average firing rate
            neuron_counts = group["sender"].value_counts()  # Number of firings per neuron
            firing_rates = neuron_counts / interval_duration * 1000  # Firing rate for each neuron
            average_firing_rate = firing_rates.mean()  # Average firing rate across neurons
            average_firing_rates_per_interval.append((interval, average_firing_rate))

        # Convert results to DataFrame for easy viewing
        total_firings_df = pd.DataFrame(total_firings_per_interval, columns=["Interval", "Total Firings"])
        average_firing_rates_df = pd.DataFrame(average_firing_rates_per_interval, columns=["Interval", "Average Firing Rate"])

        # Display results
        print("Total Firings per Interval:")
        print(total_firings_df)
        print("\nAverage Firing Rates per Interval:")
        print(average_firing_rates_df)


    def plot_average_voltage(self):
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

        '''
        data = pd.read_csv(self.file_path, sep='\t', header=None)
        data_center = pd.read_csv(self.file_path_center, sep='\t', header=None)

        data_inh = pd.read_csv(self.file_path_inh, sep='\t', header=None)
        time = data.iloc[:, 1]  # First column
        voltage = data.iloc[:, 2]  # Second column
        senders = data.iloc[:, 0] 

        time_center = data_center.iloc[:, 1]  # First column
        voltage_center = data_center.iloc[:, 2]  # Second column

        time_inh = data_inh.iloc[:, 1]  # First column
        voltage_inh = data_inh.iloc[:, 2]  # Second column
        senders_inh = data_inh.iloc[:, 0] 
        '''
 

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



        filename_mm_action = "action_multimeter-0.gdf"
        file_path_action = os.path.join(self.data_path, filename_mm_action)
        data_action_mm = pd.read_csv(file_path_action, sep='\t', header=2)

        # Group the data by neuron ID
        ind_neurons_data = data_action_mm.groupby("sender")[["time_ms","V_m", "I_syn_ex", "I_syn_in"]]

        # Number of unique neurons
        neuron_ids = ind_neurons_data.groups.keys()
        num_neurons = len(neuron_ids)

        fig, axes = plt.subplots(num_neurons, 3, figsize=(15, 5 * num_neurons), sharex=True)

        # Iterate over neurons and plot data
        for i, (neuron_id, group) in enumerate(ind_neurons_data):
            time = group["time_ms"]  # Assuming the index represents time
            axes[i, 0].plot(time, group["V_m"], label=f"Neuron {neuron_id}")
            axes[i, 0].set_ylabel("V_m")
            axes[i, 0].legend()

            axes[i, 1].plot(time, group["I_syn_ex"], label=f"Neuron {neuron_id}")
            axes[i, 1].set_ylabel("g_ex")
            axes[i, 1].legend()

            axes[i, 2].plot(time, group["I_syn_in"], label=f"Neuron {neuron_id}")
            axes[i, 2].set_ylabel("g_in")
            axes[i, 2].legend()

            # Only label the x-axis for the last row
            if i == num_neurons - 1:
                axes[i, 0].set_xlabel("Time")
                axes[i, 1].set_xlabel("Time")
                axes[i, 2].set_xlabel("Time")

        # Adjust layout
        plt.tight_layout()
        save_path = os.path.join(self.fig_path, "action_voltage_plots.png")
        fig.savefig(save_path, format='png')
        plt.show()




       # Radii array (used for naming files dynamically)
        radii = [0.1, 0.2, 0.4, 0.5]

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


        '''
        time_points = np.unique(time)
        time_points_inh = np.unique(time_inh)
        mean_voltage_over_time_exc = []
        mean_voltage_over_time_inh = []
        for t in time_points:
            voltages_at_t = voltage[time == t]  # Get all voltages at this time point
            mean_voltage_at_t = np.mean(voltages_at_t)  # Calculate mean voltage across neurons
            mean_voltage_over_time_exc.append(mean_voltage_at_t)
        for t in time_points_inh:
            voltages_at_t = voltage_inh[time == t] 
            mean_voltage_at_t = np.mean(voltages_at_t)  
            mean_voltage_over_time_inh.append(mean_voltage_at_t)
        

        # Plot voltage trace for each neuron if there are multiple
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(time_points, mean_voltage_over_time_exc, label="Membrane Potential (mV)", color='r')
        ax.plot(time_points_inh, mean_voltage_over_time_inh, label="Membrane Potential (mV)", color='b')
        ax.set_xlabel("Time (ms)")
        ax.set_ylabel("Membrane Potential (mV)")
        ax.set_title("Time-Point-Wise Average Voltage Across Neurons")
        ax.legend()

        # Save the plot in different formats
        formats = ['png']  # Modify formats as needed
        for frm in formats:
            save_path = os.path.join(self.fig_path, f"voltage_trace.{frm}")
            fig.savefig(save_path, format=frm)
            print(f"Saved plot as {save_path}")

        plt.show()
        plt.close(fig)
        '''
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
        bin_size = 5.0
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
        min_time = data_spikes["time_ms"].min()
        max_time = data_spikes["time_ms"].max()
        bins = np.arange(min_time, max_time + bin_size, bin_size)
        data_spikes["time_bin"] = pd.cut(data_spikes["time_ms"], bins, right=False)

        # Group by bins and check for empty bins
        grouped_bins = data_spikes.groupby("time_bin")
        non_empty_bins = [bin for bin, group in grouped_bins if not group.empty]
        empty_bins = [bin for bin, group in grouped_bins if group.empty]
        print('empty_bins',empty_bins)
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

        for burst in bursts:
            # Extract the start and end time of the burst range
            start_time = burst[0][0]  # First tuple's first value (start of burst)
            end_time = burst[-1][1]   # Last tuple's second value (end of burst)
            
            # Find the relevant spikes for the current burst using time_bin
            burst_times = data_spikes[(data_spikes["time_ms"] >= start_time) & (data_spikes["time_ms"] < end_time)]
            
            # Calculate the bins within the burst range (binning the time values)
            burst_bins = np.arange(start_time, end_time + bin_size, bin_size)  # Make sure to cover the end_time too
            
            # You can now process burst_times and burst_bins for further analysis
           # print(f"Burst {burst}:")
            #print(f"  Start time: {start_time}, End time: {end_time}")
            #print(f"  Number of spikes in this burst: {len(burst_times)}")
            #print(f"  Time bins: {burst_bins}")
            burst_times["burst_bin"] = pd.cut(burst_times["time_ms"], burst_bins, right=False)
            grouped_burst = burst_times.groupby("burst_bin")
            
            avg_x_y = []
            for bin, group in grouped_burst:
                if not group.empty:
                    neuron_ids = group["sender"]
                    avg_x = data_pos[data_pos["id"].isin(neuron_ids)]["x"].mean()
                    avg_y = data_pos[data_pos["id"].isin(neuron_ids)]["y"].mean()
                    avg_x_y.append((avg_x, avg_y))
            burst_trajectories.append(avg_x_y)


        self.calculate_burst_stats(burst_trajectories)    
        '''
        # Step 4: Plot burst trajectories
        plt.figure(figsize=(10, 6))
        for i, trajectory in enumerate(burst_trajectories):
            if trajectory:  # Skip empty bursts
                x_vals, y_vals = zip(*trajectory)
                plt.plot(x_vals, y_vals, marker='o', label=f"Burst {i+1}")
        plt.xlabel("X Coordinate")
        plt.ylabel("Y Coordinate")
        plt.title("Neuron Burst Trajectories")
        plt.legend()
        plt.grid()
        plt.show()
        '''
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
                if trajectory:  # Skip empty bursts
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

    def calculate_burst_stats(self, burst_trajectories):
        # Lists to store delta_x, delta_y, and distances relative to the first point
        all_deltas_x = []
        all_deltas_y = []
        all_distances = []
        num_bursts = 0
        bin_size = 5.0  # Time step in arbitrary units

        # Calculate deltas and distances relative to the first point for each burst
        for burst in burst_trajectories:
            if len(burst) < 2:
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

        # Get the maximum length of delta_x, delta_y, and distance lists
        max_len = max((len(delta_x) for delta_x in all_deltas_x), default=0)

        # Initialize arrays to store averages and variances
        avg_delta_x = []
        avg_delta_y = []
        avg_distance = []

        var_delta_x = []
        var_delta_y = []
        var_distance = []

        # Time array for plotting (index × bin_size)
        times = np.arange(max_len) * bin_size

        # Iterate over each index (from 0 to max_len - 1)
        for idx in range(max_len):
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

            # If there are valid entries at this index, compute the average and variance
            if len(valid_deltas_x) > 1:
                avg_delta_x.append(np.mean(valid_deltas_x))
                avg_delta_y.append(np.mean(valid_deltas_y))
                avg_distance.append(np.mean(valid_distances))

                var_delta_x.append(np.var(valid_deltas_x))
                var_delta_y.append(np.var(valid_deltas_y))
                var_distance.append(np.var(valid_distances))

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
        log_times = np.log(times[:len(avg_distance)])  # Avoid log(0)
        log_avg_distance = np.log(avg_distance)
        axes[3, 0].plot(log_times, log_avg_distance, label='log(distance) vs log(time)', color='purple', marker='o')
        axes[3, 0].set_title('Log(Distance) vs Log(Time)')
        axes[3, 0].set_xlabel('Log(Time)')
        axes[3, 0].set_ylabel('Log(Average Distance)')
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
