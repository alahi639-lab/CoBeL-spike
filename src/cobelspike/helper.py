from cobelspike.network import Network
import numpy as np
import os
from numpy.typing import NDArray
import pickle
import pandas as pd
from copy import deepcopy

def _modify_environment(net: Network, sim_params: dict, episode: int) -> None:
    """
    Trigger scheduled structural changes to the environment based on the episode count.

    Checks the simulation parameters for an 'environment_mode' dictionary. If the
    current episode matches the specified 'changing_episode', the environment
    geometry (obstacles and goals) is updated via the network's environment instance.

    Parameters
    ----------
    net : Network
        The network instance containing the environment to be modified.
    sim_params : dict
        Simulation configuration containing 'environment_mode', 'obstacle_list',
        'goal_list', and 'changing_episode'.
    episode : int
        The current simulation episode index.
    """
    env_mode = sim_params.get("environment_mode")
        
    if isinstance(env_mode, dict):
        change_ep = env_mode.get("changing_episode")
        if change_ep and episode in change_ep:
            change_idx = change_ep.index(episode)
            
            new_obs = env_mode.get("obstacles", [])
            new_goals = env_mode.get("goals", [])
            
            # Check whether new goals or obstacles are given
            obs = new_obs[change_idx] if new_obs else None
            goals = new_goals[change_idx] if new_goals else None

            net.env.modify_environment(obs, goals)
            print(f"Environment modified at episode {episode}")



def _get_start_position(params: dict, net: Network) -> NDArray | None:
    """
    Determine the agent's starting coordinates for the current episode.

    Supports two modes:
    1. 'random': Samples coordinates until a point is found that is inside the
       perimeter and outside obstacles.
    2. Fixed: Uses a provided coordinate pair if it is valid within the environment.

    Parameters
    ----------
    params : dict
        Parameters containing 'start_mode' (either "random" or an [x, y] array).
    net : Network
        The network instance used to validate the position against environment bounds.

    Returns
    -------
    npt.NDArray[np.float64] or None
        A 2-element array [x, y] if a valid position is found; otherwise None.
    """
    if params.get("start_mode") == "random":
        while True:
            # Sample within the typical 1x1m bounds
            pos = np.random.uniform(-0.5, 0.5, size=2)
            if net.env.is_inside(pos):
                return pos

    pos = params.get("start_mode")
    if isinstance(pos, (np.ndarray, list)) and len(pos) == 2 and net.env.is_inside(pos):
        return np.array(pos)
    else:
        return None

def _generate_trial_params(sim_params: dict, env_params: dict):
    
    """
    Generates a dataframe containing the simulation paramiters of each episode.
    
    Parameters
    ----------
    sim_params : dict
        Simulation configuration containing 'environment_mode' with parameters 
        to be changed in 'changing_episode'.
    env_params : dict
        Initial environment parameters, containing 'obstacles' and 'goals'.


    Returns
    -------
    trials: list
        Contains simulation parameters for each episode.

    """
    
    start_obstacles = env_params.get("obstacles", [])
    start_goals = env_params.get("goals")
    n_episodes = sim_params.get("n_episodes")
    changing_params = sim_params.get("environment_mode")
    
    base_params = {
        'goals': start_goals,
        'obstacles': start_obstacles,
        'steps_per_episode': sim_params.get("steps_per_episode", 100),
        'start_mode': sim_params.get("start_mode", "random"),
        'dt': sim_params.get("dt"),
        }
    
    if not changing_params or "changing_episode" not in changing_params:
        return [deepcopy(base_params) for _ in range(n_episodes)]
    
    changing_ep = changing_params.get("changing_episode") 
    n_changes = len(changing_ep)
    
    trials = []
    current_params = deepcopy(base_params)
    
    for key, values in changing_params.items():
        if key == "changing_episode":
            continue
        if len(values) != n_changes:
            raise ValueError(f"Length mismatch for changing {key}")
        
    change_idx = 0
    
    for ep in range(n_episodes):
        # Apply change if current trial matches a change point
        if change_idx < n_changes and ep == changing_ep[change_idx]:
            for key in changing_params:
                if key == "changing_episode":
                    continue
                current_params[key] = changing_params[key][change_idx]
            change_idx += 1

        # Store a snapshot of current parameters
        trials.append(deepcopy(current_params))
    print(pd.DataFrame(trials))
    return trials
    
    
def _create_data_dict(
    net: Network, ep: int, seed: int, traj: np.ndarray, structure: dict
) -> dict:
    """
    Assemble simulation results and metadata into a standardized dictionary format.

    Parameters
    ----------
    net : Network
        The network instance to extract spike and synaptic data from.
    ep : int
        Current episode index.
    seed : int
        Random seed used for this specific simulation run.
    traj : np.ndarray
        Array of [x, y] coordinates representing the agent's path.
    structure : dict
        Mapping of Global Identifiers (GIDs) to spatial or functional properties.

    Returns
    -------
    dict
        A comprehensive data dictionary containing metadata, network structure,
        spikes, weights, and trajectory.
    """
    return {
        "metadata": {
            "episode": ep,
            "seed": seed,
            "env_state": net.env.get_env(),
        },
        "structure": structure,  # Needed to map GIDs to X,Y coordinates
        "spikes": net.get_all_spike_data(),
        "weights": net.get_all_synaptic_weights(),
        "trajectory": traj,
    }


def _save_modular_data(data: dict, save_dir: str) -> None:
    """
    Serialize the simulation data dictionary to a Pickle file.

    Files are named using the convention: sim_{seed}_ep{episode}.pkl

    Parameters
    ----------
    data : dict
        The data dictionary generated by `_create_data_dict`.
    save_dir : str
        The directory path where the file should be stored.
    """
    path = os.path.join(
        save_dir,
        f"sim_{data['metadata']['seed']}_ep{data['metadata']['episode']}.pkl",
    )
    with open(path, "wb") as f:
        pickle.dump(data, f)


def _average_speed(
    trajectory: NDArray[np.float64], dt_ms: float
) -> tuple[float, float]:
    """
    Calculate the agent's average movement speed and mean step distance.

    Parameters
    ----------
    trajectory : npt.NDArray[np.float64]
        An [N, 2] array of (x, y) coordinates in meters.
    dt_ms : float
        The time interval between consecutive trajectory points in milliseconds.

    Returns
    -------
    avg_speed_cms : float
        The average speed throughout the trajectory in cm/s.
    mean_step_cm : float
        The average distance covered per time step in cm.

    Notes
    -----
    If the trajectory contains fewer than two points or the total time is zero,
    returns (0.0, 0.0).
    """
    points = np.array(trajectory)
    if len(points) < 2:
        return 0.0, 0.0

    # Calculate Euclidean distances between consecutive points (in meters)
    diffs = np.diff(points, axis=0)
    distances = np.sqrt(np.sum(diffs**2, axis=1))
    total_distance_m = np.sum(distances)

    # Calculate temporal duration
    total_time_ms = (len(points) - 1) * dt_ms
    total_time_s = total_time_ms / 1000.0

    if total_time_s == 0:
        return 0.0, 0.0

    # Convert to cm/s and return step statistics
    avg_speed_cms = (total_distance_m * 100.0) / total_time_s
    mean_step = np.mean(distances) * 100.0
    return avg_speed_cms, mean_step
