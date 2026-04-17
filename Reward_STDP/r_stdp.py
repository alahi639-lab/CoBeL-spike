from cobelspike.network_simulator import NetworkSimulator
from cobelspike.analysis import plot_multimeter
import numpy as np
import nest


def main() -> None:
    def set_vt(net, pos, step, name="name"):
        reward_value = net.get_reward(pos)
        net.pops[f"{name}_gen"].set(rate=reward_value)

    def normalize_weights(net, pos, step, name, syn_model, w_target=1, freq=5):
        if step % freq == 0:
            for neuron in net.pops[name]:
                conn = nest.GetConnections(source=neuron, synapse_model=syn_model)
                w = np.array(conn.weight)
                w_normed = w / sum(w)
                conn.weight = w_target * w_normed

    configuration = {
        "env": {
            "type": "M",
            "params": 0.3,
            "size" : 1.0,
            "obstacles": [
                [0.1, 0.05, (0.1, 0.1)],        # [width, hight, (center)]
                [0.1, 0.05, (0.2, 0.2)],
            ],
            "goals": [
                [1, 0.05, (0.3, 0.3)],          # [reward value, radius, (center)]
            ],
        },
        "input": {
            "density": 1000,  # Neurons per unit squared
            "max_rate": 15,  # Hz
            "sigma": 0.05,
        },
        "output": {
            "model": "iaf_psc_alpha",
            "n": 40,
            # --- Membrane Parameters ---
            "params": {
            "C_m": 30.0,
            "t_ref": 2.0,      # Increased to stop the "chatter"
            "tau_m": 100.0,     # Faster integration (20-30ms is more standard)
            "V_reset": 0.0,
            "V_th": 1.0,
            "E_L": 0.0,
            "V_min": -2.5
            },
            "wExc": 10.0,          # Slightly higher to compensate for lower tau_m
            "wF": 0.15,            # Sharper local excitation
            "wInh": 3.0,
            "kernel": "exponential",
            "step_size": 0.003,
        },
        "borders": {
            "max_rate": 100,  # Hz
            "sigma": 0.05,
            "weights": -100,
        },
        "noise": [
            {"target": "output", "mean": 1, "std": 1}
        ],
        "populations": [],
        "projections": [
            {
                "name": 'syn_pc_ra',
                "source": "input",
                "target": "output",
                "rule": "all_to_all",
                "synapse_model": "stdp_dopamine_synapse",
                "vt": {"name": "vt_1", "critic": "vt_critic"},
                "syn_spec": {"weight": {"distribution": "normal", "mu" : 1, "sigma" : 1}},
            },

        ],
        "tasks": [
            {"type": set_vt, "params": {"name": "vt_1"}},
            {"type": normalize_weights,
             "params": {"name": 'input', "w_target": 40, "freq": 50, "syn_model": 'syn_pc_ra'}}
        ],
        'custom_monitors':[
            {"name": "ra_monitor","type": "multimeter", 'pop': 'output', "params": 'V_m'},
        ],
        'additional_plots':[{'plot_type': plot_multimeter, 'name' : 'ra_monitor'},],
    }

    sim_params = {
        "n_episodes": 1,
        "dt": 5.0,
        "steps_per_episode": 400,
        "start_mode": "random",  # or give the location
        "environment_mode": {
            "changing_episode": [1,2],
            "goals": [
                [[1, 0.15, (0.3, 0.3)]],
                [[1, 0.15, (0.3, -0.3)]]
                ],
            "start_mode": [[0.0,-0.3], [0.0,-0.3]]
        },
        "seed": 42,
    }
    net = NetworkSimulator(configuration, plot_struct=False)
    net.run_experiment(sim_params)


if __name__ == "__main__":
    main()

