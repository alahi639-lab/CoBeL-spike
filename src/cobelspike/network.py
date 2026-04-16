import numpy as np
from functools import partial
from cobelspike.base_network import BaseNetwork
from cobelspike.analysis import (
    plot_circular_connections,
    plot_neurons,
    plot_border_connectivity,
    plot_network_structure,
)
import matplotlib.pyplot as plt
import nest


class Network(BaseNetwork):
    """
    A neural network controller using the NEST simulator.

    This class manages the lifecycle of a spiking neural network, including
    population creation, instrumentation (spike recorders), connectivity
    (projections), noise injection, and task-specific behavioral logic.

    Parameters
    ----------
    config : dict
        Configuration dictionary containing:
        - 'populations': List of dicts specifying name, model, and size.
        - 'custom_monitors': Dict for advanced recording setup.
        - 'projections': List of connectivity rules between populations.
        - 'noise': List of background activity sources (e.g., Poisson).
        - 'tasks': List of task objects or functions for the agent.
    plot_struct : bool, optional
        If True, triggers structural visualization of the network, by default False.
    """

    def __init__(self, config: dict, plot_struct: bool = False) -> None:
        """
        Initialize the NEST network by parsing the provided configuration.

        This constructor follows a specific sequence:
        1. Calls the base network initializer.
        2. Creates neuron populations and standard spike recorders.
        3. Sets up custom monitoring devices.
        4. Applies synaptic projections (connectivity).
        5. Injects background noise sources.
        6. Instantiates or wraps active tasks.

        Parameters
        ----------
        config : dict
            The full network and task specification.
        plot_struct : bool, optional
            Whether to visualize the network graph, by default False.
        """
        super().__init__(config, plot_struct)

        # Iterate through population specifications to create NEST nodes
        for spec in config.get("populations", []):
            spatial = spec.get("spatial", False)
            if spatial:
                self._create_topological_pop(spec)
            else:
                self.pops[spec["name"]] = nest.Create(
                    spec["model"], spec["n"], params=spec.get("params", {})
                )
            # Randomize model parameter (optional)
            mdl_par_rand = spec.get("mdl_par_rand", None)
            if mdl_par_rand and mdl_par_rand["flag"]:
                self._set_random_par(self.pops[spec["name"]], mdl_par_rand)
                
            # Create and connect a spike recorder for every population
            self.recorders[spec["name"]] = nest.Create("spike_recorder")
            nest.Connect(self.pops[spec["name"]], self.recorders[spec["name"]])

        # Redundant safety check: ensure all non-input populations have recorders
        for name in self.pops.keys():
            if name != "input":
                self.recorders[name] = nest.Create("spike_recorder")
                nest.Connect(self.pops[name], self.recorders[name])

        # Apply synaptic connectivity between populations
        for conn in config.get("projections", []):
            print(conn)
            self._apply_projection(conn)

        # Inject noise (e.g., poisson_generator) to maintain stochastic activity
        self.noise = {}
        for conn in config.get("noise", []):
            self._apply_noise(conn)

        # Setup specialized recording devices (e.g., multimeters for V_m)
        self._setup_custom_monitors(config.get("custom_monitors", {}))

        # Parse tasks: Distinguish between class-based and function-based tasks
        for spec in config.get("tasks", []):
            # 'task_obj' represents the class reference or callable function
            task_obj = spec["type"]
            args = spec.get("params", {})

            if isinstance(task_obj, type):
                # If it's a class: Instantiate it with the provided parameters
                self.active_tasks.append(task_obj(**args))
            else:
                # If it's a function: Wrap it with partial to preserve parameters
                self.active_tasks.append(partial(task_obj, **args))
        print(plot_struct)
        if plot_struct:
            plot_circular_connections(self.pops["output"])

            fig, ax = plt.subplots(figsize=(6, 6))
            self.env._helper_plot(ax)
            plot_neurons(self.pops["input"], ax)

            plot_border_connectivity(
                self.pops["output"],
                self.pops["borders"],
                self.env.wall_dirs,
                self.direction_masks,
                self.env,  # Ensure this variable is defined in the same scope
            )

            self.env.plot_wall_distances(np.array([0, 0.1]))
            plot_network_structure(self)

    def _apply_projection(self, conn: dict):
        """
        Apply synaptic connectivity between two neuron populations in NEST.

        This method configures the structural connectivity (who connects to whom)
        and the physiological properties (synapse models, weights, and delays)
        of the projection. It specifically handles randomized weight distributions
        and the instantiation of volume transmitters for dopamine-like neuromodulation.

        Parameters
        ----------
        conn : dict
            A dictionary defining the projection parameters:
            - "source" (str): Name of the pre-synaptic population.
            - "target" (str): Name of the post-synaptic population.
            - "rule" (str, optional): NEST connection rule (e.g., 'all_to_all',
              'fixed_indegree'). Defaults to "all_to_all".
            - "synapse_model" (str): The base NEST synapse model (e.g., 'static_synapse',
              'stdp_dopamine_synapse').
            - "name" (str): A unique identifier for the specialized synapse model.
            - "syn_spec" (dict, optional): Synaptic parameters like weight and delay.
            - "vt" (dict, optional): Volume Transmitter configuration for
              neuromodulated plasticity.

        Notes
        -----
        The method uses `nest.CopyModel` to create a custom version of the base
        synapse model for each projection, allowing for projection-specific
        parameterization. Weights can be defined as static values or as
        distributions (normal, uniform, lognormal, or distance-dependent exponential).
        """
        source = self.pops[conn["source"]]
        target = self.pops[conn["target"]]
        conn_spec = conn.get("conn_spec", {"rule":"all_to_all"})
        print(conn_spec)

        syn_model = conn.get("synapse_model")
        syn_name = conn.get("name")
        syn_spec = conn.get("syn_spec", {}).copy()
        print(syn_model, syn_name)
        nest.CopyModel(syn_model, syn_name)

        if isinstance(syn_spec.get("weight"), dict):
            w_dict = syn_spec["weight"]
            dist = w_dict.get("distribution")

            if dist == "normal":
                syn_spec["weight"] = nest.random.normal(
                    mean=float(w_dict.get("mu", 1.0)),
                    std=float(w_dict.get("sigma", 0.2)),
                )
            elif dist == "uniform":
                syn_spec["weight"] = nest.random.uniform(
                    min=float(w_dict.get("low", 0.0)),
                    max=float(w_dict.get("high", 1.0)),
                )
            elif dist == "lognormal":
                syn_spec["weight"] = nest.random.lognormal(
                    mean=float(w_dict.get("low", 0.0)),
                    std=float(w_dict.get("high", 1.0)),
                )
            elif dist == "exp_dist":
                # Spatial distance-dependent weights with exp decay (e.g., for topographic maps)
                syn_spec["weight"] = w_dict.get("max", 0.0) * nest.math.exp(
                    -nest.spatial.distance / w_dict.get("scale", 1.0)
                )
            elif dist == "gaussian":
                # Spatial distance-dependent weights with gaussian decay
                wmax = w_dict.get("max", 1.0)
                std = w_dict.get("sigma", 1.0)
                syn_spec["weight"] = wmax * nest.spatial_distributions.gaussian(
                    nest.spatial.distance, std=std)

        # Setup Neuromodulation (Volume Transmitter) logic
        if "vt" in conn:
            vt = {}
            vt_spec = conn["vt"]

            # Create the volume transmitter and a poisson generator to drive the critic
            vt["volume_transmitter"] = self.pops[vt_spec["name"]] = nest.Create(
                "volume_transmitter"
            )
            self.pops[f"{vt_spec['name']}_gen"] = nest.Create("poisson_generator")

            # Connect the critic (reward source) to the volume transmitter
            if vt_spec["critic"] in self.pops.keys():
                nest.Connect(self.pops[vt_spec["critic"]], self.pops[vt_spec["name"]])
                nest.Connect(
                    self.pops[f"{vt_spec['name']}_gen"], self.pops[vt_spec["critic"]]
                )
            else:
                # Dynamically create the critic population if it doesn't exist
                self.pops[vt_spec["critic"]] = nest.Create("iaf_psc_alpha")
                nest.Connect(self.pops[vt_spec["critic"]], self.pops[vt_spec["name"]])
                nest.Connect(
                    self.pops[f"{vt_spec['name']}_gen"], self.pops[vt_spec["critic"]]
                )

            # Associate the custom synapse model with the volume transmitter
            nest.SetDefaults(syn_name, vt)

        # Finalize and apply the connection between source and target
        syn_spec["synapse_model"] = syn_name
        nest.Connect(pre=source, post=target, conn_spec=conn_spec, syn_spec=syn_spec)

    def _apply_noise(self, conn: dict):
        """
        Inject independent stochastic noise into a target neuron population.

        This method creates a dedicated 'noise_generator' for every individual
        neuron in the target population. By using a 'one_to_one' connection
        specification, it ensures that the noise input is uncorrelated across
        the population, simulating independent background synaptic fluctuations.

        Parameters
        ----------
        conn : dict
            A dictionary defining the noise parameters:
            - "target" (str): The name of the population to receive the noise.
            - "mean" (float): The mean current (pA) of the Gaussian white noise.
            - "std" (float): The standard deviation (pA) of the Gaussian white noise.

        Notes
        -----
        The generated noise nodes are stored in the `self.noise` dictionary,
        keyed by the target population name, allowing for post-initialization
        access or parameter modification.
        """
        target_pop = self.pops[conn["target"]]
        num_neurons = len(target_pop)

        noise_nodes = nest.Create(
            "noise_generator",
            n=num_neurons,
            params={"mean": conn["mean"], "std": conn["std"]},
        )

        nest.Connect(noise_nodes, target_pop, conn_spec="one_to_one")

        self.noise[f"noise_{conn['target']}"] = noise_nodes

    def _create_topological_pop(self, params: dict):
        """

        Parameters
        ----------
        params : dict
            Contains network parameters, including population size n,
            neuron model, and optional membrane parameters.

        Returns
        -------
        None.

        """
        n_side = int(np.sqrt(params["n"]))
        x = np.linspace(-0.5, 0.5, n_side)
        y = np.linspace(-0.5, 0.5, n_side)
        xv, yv = np.meshgrid(x, y)
        candidates = np.stack([xv.ravel(), yv.ravel()], axis=1)

        coords = np.array([pt for pt in candidates if self.env.is_inside_perimeter(pt)])
        spatial_pos = nest.spatial.free(coords.tolist())
        self.pops[params["name"]] = nest.Create(
            params["model"], len(coords), params=params.get("params", {}), positions=spatial_pos
        )