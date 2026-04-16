import numpy as np
import os
from functools import partial
from numpy.typing import NDArray
import pickle
from tqdm import tqdm
import logging
from cobelspike.network import Network
from cobelspike.analysis import plot_behavior
from cobelspike.helper import (
    _modify_environment,
    _generate_trial_params,
    _create_data_dict,
    _save_modular_data,
    _get_start_position,
    _average_speed,
)
import sys
from contextlib import contextmanager
import nest

# Force the root logger to ignore anything below Error


@contextmanager
def silence_nest():
    """Redirects stdout and stderr to devnull at the system level."""
    # Open devnull
    with open(os.devnull, "w") as fnull:
        # Save the original file descriptors
        old_stdout_fileno = sys.stdout.fileno()
        old_stderr_fileno = sys.stderr.fileno()

        # Duplicate the original descriptors so we can restore them later
        saved_stdout_fd = os.dup(old_stdout_fileno)
        saved_stderr_fd = os.dup(old_stderr_fileno)

        try:
            # Redirect stdout and stderr to fnull
            os.dup2(fnull.fileno(), old_stdout_fileno)
            os.dup2(fnull.fileno(), old_stderr_fileno)
            yield
        finally:
            # Restore the original descriptors
            os.dup2(saved_stdout_fd, old_stdout_fileno)
            os.dup2(saved_stderr_fd, old_stderr_fileno)
            # Clean up the duplicates
            os.close(saved_stdout_fd)
            os.close(saved_stderr_fd)


class NetworkSimulator:
    """
    Orchestrator for Spiking Neural Network (SNN) simulations in NEST environments.

    This class manages the initialization of the network, the execution of
    multi-episode experiments, and the persistence of simulation data.

    Attributes
    ----------
    config : dict
        The extensive network configuration. See the Notes section for the
        exact required schema.
    save_dir : str
        Directory where pickle (.pkl) files and plots will be stored.
    plot_struct : bool
        Whether to generate a structural plot of the network upon initialization.

    Notes
    -----
    The `network_config` (as seen in your example) requires the following schema:

    ### 1. Environment & Objects ('env')
    - 'type' (str): Geometry (e.g., "M", "Square").
    - 'params' (float): Size/Scale parameter.
    - 'obstacles' (list): List of [width, height, (cx, cy)].
    - 'goals' (list): List of [reward, radius, (cx, cy)].

    ### 2. Neural Populations
    - 'input' (dict): Place Cell parameters (density, max_rate, sigma).
    - 'output' (dict): Motor population parameters (model, n, membrane params,
       and connectivity constants like wEc, wF, wInh).
    - 'borders' (dict): Boundary-vector cell parameters (max_rate, sigma, weights).
    - 'populations' (list): Generic list for additional NEST populations.

    ### 3. Projections & Plasticity
    - 'projections' (list): Each dict defines source, target, rule, and synapse.
    - 'vt' (dict): Inside a projection, defines Volume Transmitter and Critic.
    - 'syn_spec' (dict): Weight distributions (e.g., 'normal' with mu/sigma).

    ### 4. Logic & Monitoring
    - 'tasks' (list): Functions/classes wrapped via `partial` for per-step execution
       (e.g., weight normalization, reward delivery).
    - 'custom_monitors' (list): NEST devices like 'multimeter' for recording V_m.
    - 'additional_plots' (list): Callables used to visualize custom monitors.
    """

    def __init__(
        self,
        network_config: dict,
        save_dir: str = "sim_results",
        plot_struct: bool = True,
    ) -> None:
        """
        Initialize the simulator and prepare the output directory.

        Parameters
        ----------
        network_config : dict
            The full architectural specification of the SNN.
        save_dir : str, optional
            Path for result storage, by default "sim_results".
        plot_struct : bool, optional
            If True, shows the network graph on init, by default True.
        """
        self.config = network_config
        self.plot_struct = plot_struct
        self.save_dir = save_dir
        if not os.path.exists(self.save_dir):
            os.makedirs(self.save_dir)
        # Suppress verbose NEST output for cleaner logs
        logging.getLogger("nest").setLevel(logging.ERROR)

    def run_experiment(self, sim_params: dict, load_path: str = None) -> None:
        """
        Execute a full multi-episode simulation suite.

        This method handles the high-level loop: resetting state, modifying the
        environment according to schedule, running the agent loop, and saving data.

        Parameters
        ----------
        sim_params : dict
            Runtime parameters including:
            - "n_episodes": Total number of trials.
            - "dt": Simulation time step in ms.
            - "steps_per_episode": Max steps before timeout.
            - "start_mode": "random" or fixed [x, y].
            - "environment_mode": Dict for scheduled geometry changes.
            - "seed": Master random seed.
        load_path : str, optional
            Path to a previously saved .pkl file to load weights from.
        """
        stop_criteria = sim_params.get("stop", "find_goal")
        if callable(stop_criteria):
            args = sim_params.get("stop_args", {})
            self.check_stop = partial(stop_criteria(**args))
        elif stop_criteria == "find_goal":
            self.check_stop = _goal_found
        elif stop_criteria == "time":
            self.check_stop = _stop_time

        seed = sim_params.get("seed", 42)
        np.random.seed(seed)
        nest.SetKernelStatus({"rng_seed": seed})

        # Instantiate the Network (this creates neurons and synapses in NEST)
        net = Network(self.config, self.plot_struct)
        
        # Hot-load weights if a path is provided
        if load_path and os.path.exists(load_path):
            with open(load_path, "rb") as f:
                previous_data = pickle.load(f)
                net.set_all_synaptic_weights(previous_data["weights"])

        structure = net.get_network_structure()
        # Generate dictionaries containing goals, obstacles, steps_per_episode, start_mode for each trial
        trial_params = _generate_trial_params(sim_params, self.config["env"])

        for ep in range(sim_params["n_episodes"]):
            
            params = trial_params[ep]
            
            net.reset_transient_state()
            start_pos = _get_start_position(params, net)

            # Check if current episode requires an environment shift
            _modify_environment(net, sim_params, ep)

            # Run the actual movement/simulation loop
            trajectory = self._run_loop(net, start_pos, sim_params, ep)

            # Package and persist results
            data = _create_data_dict(net, ep, seed, trajectory, structure)
            _save_modular_data(data, self.save_dir)

            # Generate episode-end visualizations
            plot_behavior(
                os.path.join(
                    self.save_dir,
                    f"sim_{data['metadata']['seed']}_ep{data['metadata']['episode']}.pkl",
                ),
            )

            # Execute any custom population monitors defined in config
            plots = self.config.get("additional_plots", [])
            for d in plots:
                d["plot_type"](net.additional_monitors[d["name"]])

            # Console output for performance tracking
            avg_speed, avg_step = _average_speed(trajectory, sim_params["dt"])
            print(f"\n Average speed: {avg_speed:.2f}cm/s")
            print(f"\n Average step: {avg_step:.2f} cm\n")

    def _run_loop(
        self, net: Network, start_pos: NDArray, params: dict, episode: int
    ) -> NDArray[np.float64]:
        """
        Interacts agents with the environment.

        The agent moves based on the network's `dt_simulation` output. If a goal
        is reached, the agent enters a 'stay' period to simulate reward
        consumption/processing before ending the episode.

        Parameters
        ----------
        net : Network
            The active SNN instance.
        start_pos : np.ndarray
            Initial [x, y] coordinates for the episode.
        params : dict
            Simulation runtime parameters (dt, steps, etc.).
        episode : int
            Current episode index for progress tracking.

        Returns
        -------
        npt.NDArray[np.float64]
            The full trajectory of the agent as an [N, 2] array.
        """
        pos = start_pos.copy()
        traj = []

        with tqdm(
            total=params["steps_per_episode"], desc=f"Ep {episode}", leave=True
        ) as pbar:
            for step in range(params["steps_per_episode"]):
                with silence_nest():
                    dz = net.dt_simulation(params["dt"], pos, step)

                pos += dz
                traj.append(pos.copy())
                pbar.update(1)
                stop = self.check_stop(net, traj, params)
                if stop:
                    break

        return np.array(traj)


def _goal_found(net: Network, traj: NDArray, sim_params: dict) -> bool:
    stay_at_goal_duration = 500.0  # ms
    steps_to_stay = int(stay_at_goal_duration / sim_params["dt"])
    goal_value = net.env.get_goal_value(traj[-1])
    if goal_value > 0.0:
        tqdm.write(f"Goal reached in Episode {len(traj)}!")
        pos = net.env.get_goal_center(traj[-1])
        traj.append(pos.copy())
        tqdm.write(f"Staying at goal for {stay_at_goal_duration}ms...")
        for step2 in range(steps_to_stay):
            with silence_nest():
                _ = net.dt_simulation(sim_params["dt"], pos, len(traj) + step2)
                traj.append(pos.copy())

        return True
    return False


def _stop_time(net: Network, traj: NDArray, sim_params: dict) -> bool:
    return False
