
import nest
import numpy as np
import matplotlib.pyplot as plt
import os

class ActionRing:

    def __init__(self, **params):
        self.sim_time = 100.0
        self.fig_path = "../action_ring"
        self.n_parrots = 100  # Number of parrot neurons
        self.n_actions = 40  # Number of iaf_psc_alpha neurons
        self.delta_w = 3
        self.delta_w_2 = 0
        self.delta_w_3 = 0
        self.delta_phase = 10
        self.psi = 0.5
        self.winh = -600
        self.wexc = 60
        self.scale = 7
        self.weight_mean = 5.0  # Gaussian weight mean
        self.weight_std = 0.2  # Gaussian weight std

        # Assign parameters from **params
        for param, value in params.items():
            setattr(self, param, value)

    def create_network(self):
        nest.ResetKernel()

        # Create parrot neurons and Poisson generators
        self.parrot_neurons = nest.Create("parrot_neuron", self.n_parrots)
        poisson_generators = nest.Create("poisson_generator", self.n_parrots)

        rate_min =80  # Minimum Poisson generator rate (Hz)
        rate_max = 120
        rates = np.linspace(rate_min, rate_max, self.n_parrots)
        for pg, rate in zip(poisson_generators, rates):
            nest.SetStatus(pg, {"rate": rate})
        nest.Connect(poisson_generators, self.parrot_neurons,"one_to_one", syn_spec={"weight": 1.0, "delay": 1.0})
        
        # Create iaf_psc_alpha neurons
        self.action_neurons = nest.Create("iaf_psc_alpha", self.n_actions)

        self.Aux_dopamine = nest.Create("iaf_psc_alpha", self.n_actions)
        vol_trans = nest.Create('volume_transmitter', 1)
        nest.Connect(self.Aux_dopamine , vol_trans)
        new_synmode = "stdp_dopamine_synapse_with_vt"
        nest.CopyModel("stdp_dopamine_synapse" , new_synmode, {'vt': vol_trans.tolist()[0]})

        syn_params_to_action_DOP = {"A_plus": 0.065,"A_minus": -0.065,"tau_c": 200.0,"tau_n": 1.0,"Wmax": 60.0 }
        nest.SetDefaults(new_synmode, syn_params_to_action_DOP)

       # nest.Connect(self.action_neurons,self.action_neurons,syn_spec={"synapse_model": new_synmode  , "weight": 1.0})

        nest.Connect(self.action_neurons,self.action_neurons,syn_spec={"synapse_model": "static_synapse"})




        # Connect parrot neurons to iaf neurons with Gaussian weight distribution
        weight_dist = np.random.normal(self.weight_mean, self.weight_std, (self.n_parrots, self.n_actions))
        for i, parrot in enumerate(self.parrot_neurons):
            for j, iaf in enumerate(self.action_neurons):
                weight = max(0.0, weight_dist[i, j])  # Ensure no negative weights
                #print("weight",weight)
                nest.Connect(parrot, iaf, syn_spec={"weight": weight, "delay": 1.0})

        # Ring connections
        phases = np.linspace(0, 2 * np.pi * (1 - 1 / self.n_actions), self.n_actions)
        #phases = np.linspace(-np.pi, np.pi * (1 - 1 / self.n_actions), self.n_actions)

        dir_angle = phases.reshape(-1, 1)

        # Calculate pairwise phase differences
        phase_diff = dir_angle - dir_angle.T

        # Wrap phase differences to the range [-pi, pi]
        phase_diff = (phase_diff + np.pi) % (2 * np.pi) - np.pi  # Ensure phase_diff is in [-pi, pi]

        # Apply Gaussian-based weight profile (similar to a normal distribution)
        w_phase_dep = np.exp(-0.5 * (phase_diff / self.psi) ** 2)

        #w_phase_dep = np.exp(-0.5 * (dir_angle - dir_angle.T / self.psi) ** 2)
       # np.fill_diagonal(w_phase_dep, 0)
        #w_phase_dep = w_phase_dep / w_phase_dep.sum(axis=1)[:, None]

        self.w_mat_action = self.winh / self.n_actions + self.wexc * w_phase_dep
        np.fill_diagonal(self.w_mat_action, 0)
        self.w_mat_action *= self.scale
        #print("self.w_mat_action",self.w_mat_action[int(self.n_actions/2)])

        conns = nest.GetConnections(self.action_neurons, self.action_neurons)
        for i, c in enumerate(conns):
            pre = c.get("source") - int(self.action_neurons.tolist()[0])
            post = c.get("target") - int(self.action_neurons.tolist()[0])
            #print("pre",pre)
            #print("post",post)#
            #print("self.w_mat_action[post, pre]" ,self.w_mat_action[post, pre] )
            nest.SetStatus(c, {'weight': self.w_mat_action[post, pre]})

        '''
        target_neuron = self.action_neurons[10]
        conns = nest.GetConnections(self.action_neurons, target_neuron)
        
        # Retrieve and print weights
        connection_details = nest.GetStatus(conns)
        print(f"Connections to neuron {target_neuron}:")
        for i, conn in enumerate(connection_details):
            source = conn["source"]
            weight = conn["weight"]
            print(f"Connection {i + 1}: Source Neuron {source}, Weight {weight}")
        '''



        # Adjust connections to a chosen neuron
        chosen_neuron = self.action_neurons[int(self.n_actions/2)]
        for parrot in self.parrot_neurons:
            conn_params = nest.GetConnections(source=parrot, target=chosen_neuron)
            for conn in conn_params:
                current_weight = nest.GetStatus(conn, "weight")[0]
                nest.SetStatus(conn, {"weight": current_weight + self.delta_w})

        # Adjust connections to a chosen neuron
        chosen_neuron_2 = self.action_neurons[int(self.n_actions/2+self.delta_phase)]
        for parrot in self.parrot_neurons:
            conn_params = nest.GetConnections(source=parrot, target=chosen_neuron_2)
            for conn in conn_params:
                current_weight = nest.GetStatus(conn, "weight")[0]
                nest.SetStatus(conn, {"weight": current_weight + self.delta_w_2})

         # Adjust connections to a chosen neuron
        chosen_neuron_3= self.action_neurons[int(self.n_actions/2-self.delta_phase)]
        for parrot in self.parrot_neurons:
            conn_params = nest.GetConnections(source=parrot, target=chosen_neuron_3)
            for conn in conn_params:
                current_weight = nest.GetStatus(conn, "weight")[0]
                nest.SetStatus(conn, {"weight": current_weight + self.delta_w_3})


        # Spike detector for action neurons
        self.spike_detector = nest.Create("spike_recorder")
        nest.Connect(self.action_neurons, self.spike_detector)
        
        self.multimeter =nest.Create("multimeter")
        nest.SetStatus(self.multimeter, {"record_from": ["V_m", "I_syn_ex", "I_syn_in"], "interval": 0.1})
        nest.Connect(self.multimeter, chosen_neuron)
        nest.Connect(self.multimeter, chosen_neuron_2)
        #self.multimeter_zero= nest.Create("multimeter")
        nest.Connect(self.multimeter, self.action_neurons[0])

        self.spike_detector_parrot = nest.Create("spike_recorder")
        nest.Connect(self.parrot_neurons[0],self.spike_detector_parrot )




    def analyze_spikes(self):

        '''
        # Extract spike events from the spike detector
        spike_events = nest.GetStatus(self.spike_detector_parrot, "events")[0]
        spike_times = spike_events["times"]  # Spike times in ms

        # Plot the spike times
        plt.figure(figsize=(10, 5))
        plt.eventplot(spike_times, color="blue", lineoffsets=1, linelengths=1.5)
        plt.xlabel("Time (ms)")
        plt.ylabel("Spikes")
        plt.title("Spike Times of Parrot Neuron 0")
        plt.show()
        '''



        multimeter_data = nest.GetStatus(self.multimeter, "events")[0]
        times = multimeter_data["times"]
        senders = multimeter_data["senders"]
        vm_values = multimeter_data["V_m"]
        i_syn_ex_values = multimeter_data["I_syn_ex"]
        i_syn_in_values = multimeter_data["I_syn_in"]

        # Unique neuron IDs
        neuron_ids = np.unique(senders)
        num_neurons = len(neuron_ids)

        # Prepare subplots
        fig, axes = plt.subplots(num_neurons, 3, figsize=(15, 5 * num_neurons), sharex=True)
        if num_neurons == 1:
            axes = np.expand_dims(axes, axis=0)  # Ensure axes is always 2D for consistency

        # Iterate over neurons and plot data
        for i, neuron_id in enumerate(neuron_ids):
            neuron_mask = senders == neuron_id
            neuron_times = times[neuron_mask]
            neuron_vm = vm_values[neuron_mask]
            neuron_i_syn_ex = i_syn_ex_values[neuron_mask]
            neuron_i_syn_in = i_syn_in_values[neuron_mask]

            # Plot membrane potential
            axes[i, 0].plot(neuron_times, neuron_vm, label=f"Neuron {neuron_id}")
            axes[i, 0].set_ylabel("V_m (mV)")
            axes[i, 0].legend()

            # Plot excitatory synaptic current
            axes[i, 1].plot(neuron_times, neuron_i_syn_ex, label=f"Neuron {neuron_id}")
            axes[i, 1].set_ylabel("I_syn_ex (pA)")
            axes[i, 1].legend()

            # Plot inhibitory synaptic current
            axes[i, 2].plot(neuron_times, neuron_i_syn_in, label=f"Neuron {neuron_id}")
            axes[i, 2].set_ylabel("I_syn_in (pA)")
            axes[i, 2].legend()

            # Only label the x-axis for the last row
            if i == num_neurons - 1:
                axes[i, 0].set_xlabel("Time (ms)")
                axes[i, 1].set_xlabel("Time (ms)")
                axes[i, 2].set_xlabel("Time (ms)")

        # Adjust layout
        plt.tight_layout()

        # Optional: Save the plot
        # save_path = os.path.join(self.fig_path, "action_voltage_plots.png")
        # fig.savefig(save_path, format='png')

        # Display the plot
        plt.show()

        # Extract spike events
        events = nest.GetStatus(self.spike_detector, "events")[0]
        spike_senders = events["senders"]
        unique_senders = np.unique(spike_senders)
        # Calculate firing rates for all action neurons
        neuron_ids = np.array(self.action_neurons.tolist())
        firing_rates = np.array([
            np.sum(spike_senders == neuron_id) / (self.sim_time / 1000.0)
            for neuron_id in neuron_ids
        ])

        # Plot firing rates
        plt.figure(figsize=(10, 6))
        plt.bar(range(self.n_actions), firing_rates, color="skyblue")
        plt.xlabel("Neuron ID")
        plt.ylabel("Firing Rate (Hz)")
        plt.title("Firing Rate of Action Neurons")
        plt.show()

        
        
        # Extract spike times and neuron IDs
        spike_events = nest.GetStatus(self.spike_detector, "events")[0]
        spike_times = spike_events["times"]
        spike_senders = spike_events["senders"]

        # Calculate firing rates
        bin_size = 20.0  # ms
        num_bins = int(self.sim_time / bin_size)
        firing_rates = []
        for neuron in self.action_neurons:
            neuron_spikes = spike_times[spike_senders == neuron]
            firing_rate = np.histogram(neuron_spikes, bins=num_bins, range=(0, self.sim_time))[0] / (bin_size / 1000.0)
            firing_rates.append(firing_rate)

        # Plot firing rates
        plt.figure(figsize=(12, 6))
        for i, rate in enumerate(firing_rates):
            plt.plot(np.linspace(0, self.sim_time, num_bins), rate, label=f"Neuron {i}")
        plt.xlabel("Time (ms)")
        plt.ylabel("Firing Rate (Hz)")
        plt.legend()
        plt.title("Firing Rates of IAF Neurons")
        plt.show()


        # Calculate total number of spikes for each neuron
        neuron_ids = np.array(self.action_neurons.tolist())
        spike_counts = np.array([
            np.sum(spike_senders == neuron_id)
            for neuron_id in neuron_ids
        ])

        # Plot total spike counts
        plt.figure(figsize=(10, 6))
        plt.bar(range(self.n_actions), spike_counts, color="orange")
        plt.xlabel("Neuron ID")
        plt.ylabel("Number of Spikes")
        plt.title("Total Number of Spikes per Neuron")
        plt.show()


'''
def main():
    # Define the parameters, psi and wexc as arrays
    params = {
        "psi": [0.2,0.3, 0.5, 1.0, 1.2],  # Example array parameter
        "wexc": [80,70, 60, 40, 30]  # Another array parameter
    }

    # Check for array parameters
    varied_params = {k: v for k, v in params.items() if isinstance(v, (list, np.ndarray)) and len(v) > 1}

    # Ensure that the arrays for each parameter are of the same length
    if len(varied_params["psi"]) != len(varied_params["wexc"]):
        raise ValueError("The length of 'psi' and 'wexc' arrays must be the same.")

    num_plots = len(varied_params["psi"])

    # Create a figure with 2 rows and enough columns to match the number of plots (equal to num_plots)
    fig, axs = plt.subplots(2, num_plots, figsize=(15, 5 * 2), sharex=True)
    if num_plots == 1:
        axs = np.expand_dims(axs, axis=1)  # Make axs iterable in case there is only one plot

    for i, (psi_value, wexc_value) in enumerate(zip(varied_params["psi"], varied_params["wexc"])):
        # Update parameters and run simulation
        action_ring_instance = ActionRing(psi=psi_value)
        action_ring_instance.wexc = wexc_value  # Update wexc for this simulation run
        action_ring_instance.create_network()
        nest.Simulate(action_ring_instance.sim_time)

        # Analyze firing rates
        events = nest.GetStatus(action_ring_instance.spike_detector, "events")[0]
        spike_senders = events["senders"]
        neuron_ids = np.array(action_ring_instance.action_neurons)
        firing_rates = np.array([
            np.sum(spike_senders == neuron_id) / (action_ring_instance.sim_time / 1000.0)
            for neuron_id in neuron_ids
        ])

        # Identify chosen neurons
        chosen_idx = int(action_ring_instance.n_actions / 2)
        chosen_idx_2 = chosen_idx + action_ring_instance.delta_phase

        # Plot firing rates (top row)
        axs[0, i].bar(range(len(neuron_ids)), firing_rates, color='skyblue')
        axs[0, i].axvline(chosen_idx, color='red', linestyle='--', label='Chosen Neuron')
        axs[0, i].axvline(chosen_idx_2, color='green', linestyle='--', label='Chosen Neuron 2')


        if i == 0:
            axs[0, i].set_title(f"psi={psi_value} | wexc={wexc_value} | delta_w={action_ring_instance.delta_w} | delta_w_2={action_ring_instance.delta_w_2}")
        else:
            axs[0, i].set_title(f"psi={psi_value} | wexc={wexc_value}")

        axs[0, i].set_xlabel("Neuron Index")
        axs[0, i].set_xticks(range(0, len(neuron_ids), 5))  # Adjust as needed
       # axs[0, i].legend()

        # Plot weights for the chosen neuron (bottom row)
        weights = action_ring_instance.w_mat_action[chosen_idx]
        axs[1, i].plot(range(len(weights)), weights, marker='o', color='blue', label='Weights')
        axs[1, i].set_xlabel("Neuron Index")
        axs[1, i].set_ylabel("Weight Value")
        axs[1, i].axhline(0, color='gray', linestyle='--')
        axs[1, i].legend()

        # Set common Y-axis label for firing rates (only for top row)
        if i == 0:  # Add ylabel for the first column only
            axs[0, i].set_ylabel("Firing Rate (Hz)")

    # Overall title
    plt.suptitle(f"Firing Rates and Weights for psi and wexc combinations", fontsize=16)
    plt.tight_layout(rect=[0, 0, 1, 0.95])  # Adjust layout to prevent overlap
    # Ensure the "action_ring" directory exists
    output_dir = "action_ring"
    os.makedirs(output_dir, exist_ok=True)

    # Create a descriptive filename with parameter values
    param_str = "_".join([f"psi{p}_wexc{w}_delta_w_2{action_ring_instance.delta_w_2}" for p, w in zip(varied_params["psi"], varied_params["wexc"])])
    output_path = os.path.join(output_dir, f"firing_rate_and_weights_{param_str}.png")

    # Save the plot as a PNG file in the "action_ring" folder
    plt.savefig(output_path)
    plt.show()

'''


def main():
    # Define the new parameters for delta_w and weight_mean
    params = {
        "delta_w": [0.2, 0.5, 1, 2, 3, 4, 5, 8],
        "delta_w_2":[0.2, 0.5, 1, 2, 3, 4, 5, 8], 
        "delta_w_3":[0.2, 0.5, 1, 2, 3, 4, 5, 8],   # Example array parameter for delta_w
        "weight_mean": [ 5,6.5, 8, 11, 20]  # Example array parameter for weight_mean
    }

    # Ensure that the arrays for each parameter are of the same length
    varied_params = {k: v for k, v in params.items() if isinstance(v, (list, np.ndarray)) and len(v) > 1}

    num_delta_w = len(varied_params["delta_w"])
    num_weight_mean = len(varied_params["weight_mean"])

    # Create a figure with the number of rows as len(delta_w) and the number of columns as len(weight_mean)
    fig, axs = plt.subplots(num_delta_w, num_weight_mean, figsize=(15, 5 * num_delta_w), sharex=True)

    if num_delta_w == 1:
        axs = np.expand_dims(axs, axis=0)  # Make axs iterable in case there is only one row

    # Iterate over all combinations of delta_w and weight_mean
    for i, delta_w_value in enumerate(varied_params["delta_w"]):
        for j, weight_mean_value in enumerate(varied_params["weight_mean"]):
            # Update parameters and run simulation
            action_ring_instance = ActionRing(delta_w=delta_w_value,delta_w_2=delta_w_value,delta_w_3=delta_w_value)
            action_ring_instance.weight_mean = weight_mean_value  # Update weight_mean for this simulation run
            action_ring_instance.create_network()
            nest.Simulate(action_ring_instance.sim_time)

            # Analyze firing rates
            events = nest.GetStatus(action_ring_instance.spike_detector, "events")[0]
            spike_senders = events["senders"]
            neuron_ids = np.array(action_ring_instance.action_neurons)
            firing_rates = np.array([
                np.sum(spike_senders == neuron_id) / (action_ring_instance.sim_time / 1000.0)
                for neuron_id in neuron_ids
            ])

            # Identify chosen neurons
            chosen_idx = int(action_ring_instance.n_actions / 2)
            chosen_idx_2 = chosen_idx + action_ring_instance.delta_phase
            chosen_idx_3 = chosen_idx - action_ring_instance.delta_phase
            # Plot firing rates
            axs[i, j].bar(range(len(neuron_ids)), firing_rates, color='blue')
            axs[i, j].axvline(chosen_idx, color='red', linestyle='--', label='Chosen Neuron')
            axs[i, j].axvline(chosen_idx_2, color='green', linestyle='--', label='Chosen Neuron 2')
            axs[i, j].axvline(chosen_idx_3, color='green', linestyle='--', label='Chosen Neuron 3')
            # Set title with delta_w, weight_mean for this combination
            axs[i, j].set_title(f"del_w={delta_w_value} | w_av={weight_mean_value}")
            axs[i, j].set_xlabel("id")
            axs[i, j].set_ylabel("FR")
            #axs[i, j].legend()
    plt.suptitle(f"FR for delw and e_av combinations with w_exc{action_ring_instance.wexc} and psi{action_ring_instance.psi}", fontsize=14)
    plt.tight_layout(rect=[0, 0, 1, 0.95])  # Adjust layout to prevent overlap
    # Ensure the "action_ring" directory exists
    output_dir = "action_ring"
    os.makedirs(output_dir, exist_ok=True)

    # Create a descriptive filename with parameter values
    param_str =  "_".join([f"d_w{d}" for d in varied_params["delta_w"]])
    output_path = os.path.join(output_dir, f"short_time_three_weights_firing_rate_{param_str}_w_exc{action_ring_instance.wexc}_delta_90_degree.png")

    # Save the plot as a PNG file in the "action_ring" folder
    plt.savefig(output_path)

    # Optionally show the plot (if you still want to display it interactively)
    plt.show()

    print(f"Plot saved to {output_path}")



if __name__ == "__main__":
    main()



# Main script

'''
action_ring_instance = ActionRing()
action_ring_instance.create_network()
nest.Simulate(1000.0)
action_ring_instance.analyze_spikes()
'''
