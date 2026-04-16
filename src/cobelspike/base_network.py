import numpy as np
from cobelspike.environment import Environment
from numpy.typing import NDArray
import os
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


class BaseNetwork:
    """
    Instantiate a base network.

    Instantiate the basic components, like input, border and ring attractor

    Parameters
    ----------
    config : dict
        Configuration of the network, parameters for basic components
    plot_struct : bool
        Boolean to plot the structure of the network
    """

    def __init__(self, config: dict, plot_struct: bool = False) -> None:
        nest.ResetKernel()
        self.params = config
        self.env = Environment(config["env"])
        self.pops = {}
        self.recorders = {}
        self.additional_monitors = {}

        self._setup_input(config["input"])
        self._setup_output(config["output"])
        self._setup_borders(config["borders"])

        self.active_tasks = []

    def _setup_input(self, params: dict) -> None:
        """
        Initialize a standardized Poisson input population based on environment
        geometry.

        Creates a grid of Poisson generators and parrot neurons, filtering out
        coordinates that fall outside the environment's defined perimeter.

        Parameters
        ----------
        params : dict
            Configuration dictionary containing 'density' (total candidate points).

        Returns
        -------
        None
        """
        n_side = int(np.sqrt(params["density"]))
        b = self.env.env_size / 2
        x = np.linspace(-b, b, n_side)
        y = np.linspace(-b, b, n_side)
        xv, yv = np.meshgrid(x, y)
        candidates = np.stack([xv.ravel(), yv.ravel()], axis=1)

        coords = np.array([pt for pt in candidates if self.env.is_inside_perimeter(pt)])
        spatial_pos = nest.spatial.free(coords.tolist())
        self.pops["input_generators"] = nest.Create(
            "poisson_generator", len(coords), positions=spatial_pos
        )

        self.pops["input"] = nest.Create(
            "parrot_neuron", len(coords), positions=spatial_pos
        )

        nest.Connect(self.pops["input_generators"], self.pops["input"], "one_to_one")
        self.recorders["input"] = nest.Create("spike_recorder")
        nest.Connect(self.pops["input"], self.recorders["input"])
        
    def _setup_output(self, params: dict) -> None:
        """
        Set up a circular output population with custom exponential
        Mexican Hat connectivity.

        Arranges neurons in a ring and calculates recurrent weights based on
        spatial distance using a combination of excitatory and inhibitory components.

        Parameters
        ----------
        params : dict
            Configuration dictionary containing:
            - 'n': Number of neurons.
            - 'model': The NEST neuron model type.
            - 'params': Parameters for the neuron model.
            - 'wEc', 'wF', 'wInh': Weights and scale for the connectivity profile.

        Returns
        -------
        None
        """
        n = params["n"]
        radius = self.env.env_size / 2

        # 1. Arrange neurons in a circle
        angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
        coords = np.stack([radius * np.cos(angles), radius * np.sin(angles)], axis=1)

        # 2. Create in NEST with 'free' positions
        spatial_pos = nest.spatial.free(coords.tolist())
        self.pops["output"] = nest.Create(
            params["model"], n, positions=spatial_pos, params=params["params"]
        )
        pos = np.array(self.pops["output"].spatial["positions"])
        self.output_angles = np.arctan2(pos[:, 1], pos[:, 0])
        
        # Randomize model parameter (optional)
        mdl_par_rand = params.get("mdl_par_rand", None)
        if mdl_par_rand and mdl_par_rand["flag"]:
            self._set_random_par(self.pops["output"], mdl_par_rand)
        
        # 3. Compute the weight matrix with the given kernel
        kernel = params.get("kernel", "exponential")
        if kernel == "exponential":
            w_dist = (
                params["wExc"] * nest.math.exp(
                    -nest.spatial.distance / params["wF"]
                    )
                - params["wInh"]
            )
        elif kernel == "gaussian":
            scale = params.get("scale", 1.0)
            w_dist = scale * (
                params["wExc"] * nest.math.exp(
                        -0.5 * (nest.spatial.distance / params["wF"])**2
                    )
                - (params["wInh"] / n)
            )
            
        # 4. Connect recurrently
        nest.Connect(
            self.pops["output"],
            self.pops["output"],
            conn_spec={"rule": "pairwise_bernoulli", "p": 1, "allow_autapses": False},
            syn_spec={"weight": w_dist},
        )

        self.recorders["output"] = nest.Create("spike_recorder")
        nest.Connect(self.pops["output"], self.recorders["output"])

    def _setup_borders(self, params: dict) -> None:
        """
        Initialize border cells and connect them to output units based on direction.

        Maps cardinal wall directions to specific angular "wedges" of the
        output population, enabling direction-selective input.

        Parameters
        ----------
        params : dict
            Configuration dictionary containing 'weights' for the connections.

        Returns
        -------
        None

        Notes
        -----
        The direction masks are defined as follows:
        - 0 (North): [0, pi]
        - 1 (East): [-pi/2, pi/2]
        - 2 (South): [-pi, 0]
        - 3 (West): [pi/2, pi] or [-pi, -pi/2]
        """
        self.pops["borders"] = nest.Create(
            "poisson_generator",
            len(self.env.get_wall_centers()),
            positions=nest.spatial.free(self.env.get_wall_centers().tolist()),
        )
        ra_pop = self.pops["output"]
        ra_pos = np.array(ra_pop.spatial["positions"])
        ra_angles = np.arctan2(ra_pos[:, 1], ra_pos[:, 0])

        self.direction_masks = {
            0: (ra_angles >= 0) & (ra_angles <= np.pi),
            1: (ra_angles >= -np.pi / 2) & (ra_angles <= np.pi / 2),
            2: (ra_angles >= -np.pi) & (ra_angles <= 0),
            3: (ra_angles >= np.pi / 2) | (ra_angles <= -np.pi / 2),
        }

        for i, d in enumerate(self.env.wall_dirs):
            target_indices = np.where(self.direction_masks[d])[0].tolist()
            target_nodes = ra_pop[target_indices]

            nest.Connect(
                self.pops["borders"][i : i + 1],
                target_nodes,
                conn_spec={"rule": "all_to_all"},
                syn_spec={"weight": params["weights"], "delay": 0.1},
            )
    
    def _set_random_par(self, pop: nest.NodeCollection, rnd_par_dict: dict):
        """
        Generates stochastic values taken from a uniform distribution 
        for a specified neuron parameter.

        Parameters
        ----------
        pop : nest.NodeCollection
            A neuron population.
        rnd_par_dict : dict
            Contains "par", the parameter to be randomized and the 
            value of the deviation from the default "def_val".

        Returns
        -------
        None.

        """
        seed = nest.rng_seed
        rng = np.random.default_rng(seed)
        
        default_param = nest.GetStatus(pop[0], rnd_par_dict["par"])[0]
        print(default_param)
        dev_val = rnd_par_dict["dev_val"]
        
        rnd_val = rng.uniform(default_param - dev_val,
                              default_param + dev_val,
                              size = len(pop))
        nest.SetStatus(pop, rnd_par_dict["par"], rnd_val)
        
        
    def _setup_custom_monitors(self, monitor_specs: dict):
        """
        Initialize and connect NEST recording devices based on a specification list.

        All created devices are stored in the `self.monitors` list for centralized
        management and resetting.

        Parameters
        ----------
        monitor_specs : list of dict
            A list of dictionaries where each dict defines:
            - name : str, unique identifier for the monitor.
            - type : str, either "multimeter" or "spike_recorder".
            - pop : str, the name of the population to monitor.
            - params : str or list, variables to record (required for multimeters).
        """
        for spec in monitor_specs:
            m_type = spec["type"]
            m_name = spec["name"]
            target_pop_name = spec["pop"]

            if target_pop_name not in self.pops:
                print(f"Warning: Population '{target_pop_name}' not found.")
                continue

            target_pop = self.pops[target_pop_name]

            if m_type == "multimeter":
                record_from = spec["params"]
                if isinstance(record_from, str):
                    record_from = [record_from]

                device = nest.Create(
                    "multimeter", params={"record_from": record_from, "label": m_name}
                )
                nest.Connect(device, target_pop)
                self.additional_monitors[m_name] = device

            elif m_type == "spike_recorder":
                device = nest.Create("spike_recorder", params={"label": m_name})
                nest.Connect(target_pop, device)
                self.additional_monitors[m_name] = device

    def reset_custom_monitors(self):
        """
        Clear the internal buffers of all monitors in the self.monitors list.

        Sets 'n_events' to 0 for every device, ensuring the next episode
        starts with a clean data set.
        """
        for _, device in self.additional_monitors.items():
            device.set(n_events=0)

    def reset_transient_state(self):
        """
        Reset membrane potentials and clears spike recorders.
        Weights are preserved because we do not reset the NEST kernel.
        """
        with silence_nest():
            for _, pop in self.pops.items():
                status = pop.get()
                if "V_m" in status:
                    min_v = _to_scalar(status.get("V_reset", -70.0))
                    max_v = _to_scalar(status.get("V_th", -55.0))
                    pop.set(V_m=nest.random.uniform(min=min_v, max=max_v))
            for recorder in self.recorders.values():
                recorder.n_events = 0
        self.reset_custom_monitors()
        _reset_state_variables()

    def get_reward(self, agent_position: NDArray[np.float64]) -> float:
        """
        Retrieve the reward value for a given position from the environment.

        Parameters
        ----------
        agent_position : NDArray[np.float64]
            The current (x, y) coordinates of the agent.

        Returns
        -------
        float
            The reward value associated with the current location.
        """
        return self.env.get_goal_value(agent_position)

    def _update_position(self) -> NDArray[np.float64]:
        """
        Calculate the agent's movement vector via population vector decoding.

        Decodes the spikes from the output population by computing the weighted
        average of preferred directions (angles), then scales the result by
        the defined step size.

        Returns
        -------
        NDArray[np.float64]
            A 2D vector [dx, dy] representing the displacement for the current step.
        """
        events = self.recorders["output"].get("events")
        times = events["times"]
        senders = events["senders"]

        recent_mask = times > self.current_time
        recent_senders = senders[recent_mask]
        first_gid = self.pops["output"][0].global_id
        indices = (recent_senders - first_gid).astype(int)
        weights = np.bincount(indices, minlength=len(self.output_angles))

        # Inside _update_position
        total_spikes = np.sum(weights)
        if total_spikes > 0:
            dx = np.sum(weights * np.cos(self.output_angles)) / total_spikes
            dy = np.sum(weights * np.sin(self.output_angles)) / total_spikes
            # Now multiply by step size
            return self.params["output"]["step_size"] * np.array([dx, dy])
        else:
            return np.array([0.0, 0.0])

    def _update_tasks(self, agent_position: NDArray[np.float64], step: int):
        """
        Execute all registered active tasks.

        Parameters
        ----------
        agent_position : NDArray[np.float64]
            The current (x, y) coordinates of the agent.
        step : int
            The current simulation step index.

        Returns
        -------
        None
        """
        for task in self.active_tasks:
            # We pass 'self' so the task has full access to the Network
            task(self, agent_position, step)

    def _update_time(self):
        """
        Synchronize the internal network clock with the NEST biological time.

        Returns
        -------
        None
        """
        self.current_time = nest.biological_time

    def get_all_spike_data(self) -> dict:
        """
        Retrieve spike events for all monitored populations.

        Returns
        -------
        dict
            A dictionary where keys are population names and values are
            dictionaries containing 'senders' and 'times' lists.
        """
        data = {}
        for name, recorder in self.recorders.items():
            events = recorder.get("events")
            # We include the GIDs here so they can be mapped to positions later
            data[name] = {
                "senders": events["senders"].tolist(),
                "times": events["times"].tolist(),
            }
        return data

    def get_all_synaptic_weights(self) -> dict:
        """
        Extract synaptic weights for all projections defined in the configuration.

        Returns
        -------
        dict
            A dictionary mapping source-to-target labels to their respective
            NEST connection data (source GIDs, target GIDs, and weights).
        """
        weight_data = {}
        for conn_dict in self.params.get("projections", []):
            src = conn_dict["source"]
            tgt = conn_dict["target"]
            label = f"{src}_to_{tgt}"

            conns = nest.GetConnections(self.pops[src], self.pops[tgt])
            if len(conns) > 0:
                # Get source GID, target GID, and weight for reconstruction
                weight_data[label] = conns.get(["source", "target", "weight"])
        return weight_data

    def get_network_structure(self) -> dict:
        """
        Retrieve the spatial structure and global IDs of the network populations.

        Returns
        -------
        dict
            A dictionary containing GIDs and (x, y) positions for
            all spatial populations.
        """
        structure = {}
        for name, pop in self.pops.items():
            if hasattr(pop, "spatial") and pop.spatial is not None:
                structure[name] = {
                    "gids": pop.get("global_id"),
                    "positions": np.array(pop.spatial["positions"]).tolist(),
                }
        return structure

    def set_all_synaptic_weights(self, weight_data: dict):
        """
        Apply a set of saved synaptic weights to the current network instance.

        Parameters
        ----------
        weight_data : dict
            A dictionary containing source-to-target weight information,
            matching the format of `get_all_synaptic_weights`.

        Returns
        -------
        None
        """
        for label, data in weight_data.items():
            src_name, _, tgt_name = label.partition("_to_")
            conns = nest.GetConnections(self.pops[src_name], self.pops[tgt_name])
            conns.set(weight=data["weight"])

        print("Successfully loaded synaptic weights from previous state.")

    def dt_simulation(
        self, dt: float, agent_position: NDArray[np.float64], step: int
    ) -> NDArray[np.float64]:
        """
        Perform a single discrete-time simulation step.

        Updates input/border rates, advances the NEST simulation, executes
        background tasks, and returns the calculated movement vector.

        Parameters
        ----------
        dt : float
            The duration of the simulation step in milliseconds.
        agent_position : NDArray[np.float64]
            The current (x, y) coordinates of the agent.
        step : int
            The current iteration/step index.

        Returns
        -------
        NDArray[np.float64]
            The displacement vector [dx, dy] for the current step.
        """
        self._update_time()

        # 1. Update rates for THIS step
        _update_input_rates(self, agent_position)
        _update_borders_rates(self, agent_position)

        # 2. Advance the clock
        nest.Simulate(dt)

        self._update_tasks(agent_position, step)
        return self._update_position()


def _update_borders_rates(
    net: BaseNetwork, agent_position: NDArray[np.float64]
) -> None:
    """
    Update the firing rates of border cells based on the agent's position.

    Calculates a linear ramp profile where the firing rate is maximal at
    distance zero and decreases to zero at a distance defined by the
    population's sigma parameter.

    Parameters
    ----------
    net : BaseNetwork
        The network object containing border populations and parameters.
    agent_position : npt.NDArray[np.float64]
        The current (x, y) coordinates of the agent.

    Returns
    -------
    None
    """
    # rates = net.params["borders"]["max_rate"] * np.exp(
    #   -(net.env.get_distance_to_walls(agent_position)**2)
    #    / (2 * net.params["borders"]["sigma"]**2 )
    # )
    # Linear Ramp: Starts at distance = 2*sigma, max at distance = 0
    dist = net.env.get_distance_to_visible_walls(agent_position)
    max_dist = net.params["borders"]["sigma"]
    rates = net.params["borders"]["max_rate"] * (np.maximum(0, 1 - (dist / max_dist)))
    net.pops["borders"].set(rate=rates)
    # nest.SetStatus(net.pops['borders'], [{"rate": r} for r in rates])


def _update_input_rates(net: BaseNetwork, agent_position: NDArray[np.float64]) -> None:
    """
    Update input generator rates using a Gaussian spatial profile.

    Computes activation based on the squared Euclidean distance between
    the agent and the spatial positions of the input generators.

    Parameters
    ----------
    net : BaseNetwork
        The network object containing input generators and spatial positions.
    agent_position : npt.NDArray[np.float64]
        The current (x, y) coordinates of the agent.

    Returns
    -------
    None
    """
    pos_nest = np.array(net.pops["input_generators"].spatial["positions"])
    diff = pos_nest - agent_position
    dist_sq = np.sum(diff**2, axis=1)
    rates = net.params["input"]["max_rate"] * np.exp(
        -dist_sq / (2 * net.params["input"]["sigma"] ** 2)
    )

    net.pops["input_generators"].set(rate=rates)
    # nest.SetStatus(net.pops['input_generators'], [{"rate": r} for r in rates])

def _reset_state_variables():
    all_conns = nest.GetConnections()
    if len(all_conns) == 0:
        return

    unique_models = set(all_conns.get('synapse_model'))
    current_time = nest.biological_time

    # NEST 3.x Read-Only/Metadata keys that cause UnaccessedDictionaryEntry
    forbidden_keys = {
        'source', 'target', 'synapse_model', 'weight', 'delay',
        'receptor_type', 'port', 'receptor', 'sizeof',
        'synapse_id', 'target_thread', 'element_type'
    }
    time_keys = {'t_last_update', 'last_spike', 't_last_spike'}

    for model_name in unique_models:
        model_conns = all_conns[all_conns.synapse_model == model_name]
        defaults = nest.GetDefaults(model_name)
        current_status = model_conns[0].get()
        reset_dict = {}
        for key, value in current_status.items():
            # 1. Skip strictly forbidden/read-only metadata
            if key in forbidden_keys:
                continue
            # 2. Sync time-based state
            if key in time_keys:
                reset_dict[key] = current_time
            # 3. Reset dynamic state variables (things not in defaults)
            elif key not in defaults and isinstance(value, (int, float)):
                reset_dict[key] = 0.0
        # Final safety: only call set if we actually found variables to reset
        if reset_dict:
            try:
                model_conns.set(reset_dict)
            except nest.NESTError as e:
                print(f"Error resetting {model_name}: {e}")

def _to_scalar(val: list | tuple | float) -> float:
    """
    Convert an input value to a float scalar.

    Parameters
    ----------
    val : list, ndarray, tuple, or scalar
        The value to be converted.

    Returns
    -------
    float
        The first element if `val` is a collection, otherwise the float value.
    """
    if isinstance(val, (list, np.ndarray, tuple)):
        return float(val[0])
    return float(val)
