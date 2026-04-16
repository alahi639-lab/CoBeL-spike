import numpy as np
from matplotlib.axes import Axes
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection, PatchCollection
from matplotlib import patches
import pickle

import nest


def plot_circular_connections(pop, source_idx=0):
    # 'pop' should be the NEST NodeCollection (e.g., self.pops['output'])

    # 1. Extract data correctly from the NodeCollection
    # We need the IDs as a list/array for indexing, but spatial from the object
    all_gids = pop

    source_gid = all_gids[source_idx]

    pos = np.array(all_gids.spatial["positions"])

    # 2. Geometry calculations
    angles = np.arctan2(pos[:, 1], pos[:, 0])
    source_angle = angles[source_idx]
    source_pos = pos[source_idx]

    rel_angles = (angles - source_angle + np.pi) % (2 * np.pi) - np.pi

    # 3. Get Connections
    conns = nest.GetConnections(source_gid)
    weights = np.array(conns.get("weight"))
    target_gids = np.array(conns.get("target"))

    # Map target GIDs to indices for plotting
    # 1. Convert to list so they are hashable
    all_gids_list = all_gids.tolist()
    gid_to_idx = {gid: i for i, gid in enumerate(all_gids_list)}

    # 2. Only include targets that are actually in this population
    # This prevents the KeyError for external connections
    valid_mask = np.isin(target_gids, all_gids_list)
    target_gids = target_gids[valid_mask]
    weights = weights[valid_mask]

    # 3. Now map to indices safely
    target_indices = [gid_to_idx[tgid] for tgid in target_gids]
    target_pos = pos[target_indices]
    target_rel_angles = rel_angles[target_indices]

    # --- Plotting ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    # Subplot 1: Angular Profile
    sort_idx = np.argsort(target_rel_angles)
    ax1.plot(target_rel_angles[sort_idx], weights[sort_idx], "b-o", markersize=3)
    ax1.axvline(0, color="red", linestyle="--", label="Source")
    ax1.set_title("Synaptic Weight vs. Relative Angle")
    ax1.set_xlabel("Radians")
    ax1.set_ylabel("Weight")

    # Subplot 2: Spatial Map
    # Plot all neurons as background
    ax2.scatter(pos[:, 0], pos[:, 1], c="lightgrey", s=10, alpha=0.3)

    # Create synapse lines
    segments = [[source_pos[:2], t_p[:2]] for t_p in target_pos]
    lc = LineCollection(segments, array=weights, cmap="viridis", linewidths=1.5)
    line_plot = ax2.add_collection(lc)

    # Highlight source
    ax2.scatter(source_pos[0], source_pos[1], c="red", s=60, zorder=5)

    fig.colorbar(line_plot, ax=ax2, label="Weight Strength")
    ax2.set_title("Spatial Connection Map")
    ax2.set_aspect("equal")

    plt.tight_layout()
    plt.show()


def plot_neurons(pop, ax: Axes):
    pos_tuple = pop.spatial["positions"]
    # Convert to NumPy for easy manipulation/plotting
    neuron_positions = np.array(pos_tuple[:])
    ax.scatter(
        neuron_positions[:, 0],
        neuron_positions[:, 1],
        s=10,
        color="blue",
        alpha=0.6,
        label="Place Cell Centers",
    )


def plot_behavior(data_path: str, show: bool = True, save: bool = True):
    with open(data_path, "rb") as f:
        data = pickle.load(f)

    # Filter out the input_generator from the spikes dictionary
    all_spikes = data["spikes"]
    filtered_spikes = {
        name: s for name, s in all_spikes.items() if "input" != name.lower()
    }

    pop_names = list(filtered_spikes.keys())
    num_pops = len(pop_names)

    # Setup figure: 1 column for stacked rasters, 1 for spatial
    fig = plt.figure(figsize=(16, 4 * max(num_pops, 2)))
    gs = fig.add_gridspec(num_pops, 2, width_ratios=[1, 1.2])

    # --- 1. RASTER SUBPLOTS (Left Column) ---
    cmap = plt.get_cmap("tab10")

    for i, pop_name in enumerate(pop_names):
        ax_r = fig.add_subplot(gs[i, 0])
        spike_dict = filtered_spikes[pop_name]

        ax_r.scatter(
            spike_dict["times"],
            spike_dict["senders"],
            s=2,
            color=cmap(i + 1),
            alpha=0.6,
        )  # i+1 to skip the first color

        ax_r.set_title(f"Raster: {pop_name}", fontsize=12)
        ax_r.set_ylabel("GID")
        if i == num_pops - 1:
            ax_r.set_xlabel("Time (ms)")
        else:
            ax_r.set_xticklabels([])

    # --- 2. SPATIAL PLOT (Right Column) ---
    ax_spatial = fig.add_subplot(gs[:, 1])

    env = data["metadata"]["env_state"]
    traj = np.array(data["trajectory"])

    # Environment Rendering (Walls, Obstacles, Goals)
    p_count = env["perimeter_count"]
    lc_p = LineCollection(env["walls"][:p_count], colors="black", lw=3, zorder=4)
    ax_spatial.add_collection(lc_p)

    if env["obstacles_count"] > 0:
        obs_patches = []
        for i in range(env["obstacles_count"]):
            start_idx = p_count + (i * 4)
            vertices = env["walls"][start_idx : start_idx + 4, 0, :]
            obs_patches.append(
                patches.Polygon(vertices, closed=True, color="red", alpha=0.3)
            )
        ax_spatial.add_collection(
            PatchCollection(obs_patches, match_original=True, zorder=2)
        )

    if env["goals"].size > 0:
        for goal in env["goals"]:
            ax_spatial.add_patch(
                patches.Circle((goal[2], goal[3]), goal[1], color="green", alpha=0.2)
            )
            ax_spatial.text(
                goal[2],
                goal[3],
                f"G:{goal[0]}",
                ha="center",
                va="center",
                fontweight="bold",
            )

    # Trajectory
    if len(traj) > 0:
        ax_spatial.plot(
            traj[:, 0], traj[:, 1], color="blue", lw=2, label="Path", zorder=5
        )
        ax_spatial.scatter(
            traj[0, 0], traj[0, 1], color="cyan", label="Start", zorder=6
        )
        ax_spatial.scatter(
            traj[-1, 0], traj[-1, 1], color="magenta", marker="x", label="End", zorder=6
        )

    ax_spatial.set_aspect("equal")
    ax_spatial.set_title(f"Trajectory: Ep {data['metadata']['episode']}")

    # Dynamic limits
    coords = env["walls"].reshape(-1, 2)
    ax_spatial.set_xlim(coords[:, 0].min() - 0.05, coords[:, 0].max() + 0.05)
    ax_spatial.set_ylim(coords[:, 1].min() - 0.05, coords[:, 1].max() + 0.05)
    ax_spatial.legend(loc="lower right")

    plt.tight_layout()

    if save:
        plt.savefig(data_path.replace(".pkl", ".png"), dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close()


def plot_id_multimeter(device, neuron_idx=0, title="Neural Activity", save_path=None):
    """
    Plots data from a NEST multimeter for a specific neuron index.

    Parameters
    ----------
    device : nest.lib.hl_api_types.NodeCollection
        The NEST multimeter device to extract data from.
    neuron_idx : int, optional
        The index of the neuron within the recorded population to plot.
        Defaults to 0.
    title : str, optional
        Title for the plot.
    save_path : str, optional
        If provided, saves the figure to this path instead of showing it.
    """
    # 1. Extract the events dictionary
    data = nest.GetStatus(device, "events")[0]

    if not data or "times" not in data:
        print("No data found in the provided device.")
        return

    # 2. Filter data for the specific neuron
    senders = data["senders"]
    unique_senders = np.unique(senders)

    if neuron_idx >= len(unique_senders):
        print(
            f"Index {neuron_idx} out of bounds. Only {len(unique_senders)} neurons recorded."
        )
        return

    target_gid = unique_senders[neuron_idx]
    mask = senders == target_gid

    # 3. Identify variables to plot (excluding metadata)
    excluded = {"times", "senders"}
    variables = [k for k in data.keys() if k not in excluded]

    if not variables:
        print("No recorded variables (like V_m) found in multimeter.")
        return

    # 4. Generate Plot
    fig, axes = plt.subplots(
        len(variables),
        1,
        sharex=True,
        figsize=(10, 3 * len(variables)),
        constrained_layout=True,
    )

    if len(variables) == 1:
        axes = [axes]

    times = data["times"][mask]

    for ax, var in zip(axes, variables):
        values = data[var][mask]
        ax.plot(times, values, label=f"GID: {target_gid}", color="tab:blue")

        # Add a threshold line if it's Membrane Potential
        if var == "V_m":
            ax.axhline(
                y=-55.0, color="red", linestyle="--", alpha=0.6, label="Threshold"
            )
            ax.set_ylabel("V_m (mV)")
        else:
            ax.set_ylabel(var)

        ax.legend(loc="upper right")
        ax.grid(True, which="both", linestyle=":", alpha=0.5)

    axes[-1].set_xlabel("Time (ms)")
    fig.suptitle(f"{title} (Neuron Index {neuron_idx})")

    if save_path:
        plt.savefig(save_path)
        plt.close()
    else:
        plt.show()


def plot_multimeter(device, title="Population Dynamics", save_path=None):
    """
    Plots all recorded neurons from a single multimeter together on the same axes.

    Parameters
    ----------
    device : NodeCollection
        The NEST multimeter device object.
    title : str
        The title for the plot.
    save_path : str, optional
        Path to save the figure. If None, the plot is displayed.
    """
    # 1. Extract data from the device
    data = device.get("events")
    if not data or "senders" not in data:
        print("No data found in the provided device.")
        return

    senders = data["senders"]
    unique_senders = np.unique(senders)
    times = data["times"]

    # Identify variables (e.g., V_m)
    variables = [k for k in data.keys() if k not in {"times", "senders"}]

    # 2. Setup Figure
    fig, axes = plt.subplots(
        len(variables),
        1,
        sharex=True,
        figsize=(12, 4 * len(variables)),
        constrained_layout=True,
    )
    if len(variables) == 1:
        axes = [axes]

    # 3. Plot each variable
    for ax, var in zip(axes, variables):
        for gid in unique_senders:
            mask = senders == gid
            ax.plot(times[mask], data[var][mask], alpha=0.7, label=f"GID {gid}")

        ax.set_ylabel(f"{var} (mV)" if var == "V_m" else var)
        ax.grid(True, linestyle=":", alpha=0.5)

        # Add the firing threshold line for V_m
        if var == "V_m":
            ax.axhline(
                y=np.max(data[var]),
                color="red",
                linestyle="--",
                linewidth=1.5,
                label="Threshold",
            )

    axes[0].legend(
        loc="upper right", ncol=min(len(unique_senders), 5), fontsize="small"
    )
    axes[-1].set_xlabel("Time (ms)")
    fig.suptitle(title)

    if save_path:
        plt.savefig(save_path)
        plt.close()
    else:
        plt.show()


def plot_border_connectivity(ra_pop, border_pop, border_dirs, direction_masks, env):

    # 1. Extract Positions
    ra_pos = np.array(ra_pop.spatial["positions"])
    border_pos = np.array(border_pop.spatial["positions"])

    fig, ax = plt.subplots(figsize=(8, 8))
    colors = ["red", "blue", "green", "orange"]
    labels = ["North (0)", "East (1)", "South (2)", "West (3)"]
    env._helper_plot(ax)
    # 2. Plot RA background (wedges)
    # This shows the "target zones" for each direction
    for d, mask in direction_masks.items():
        ax.scatter(ra_pos[mask, 0], ra_pos[mask, 1], c=colors[d], alpha=0.5, s=15)

    # 3. Plot ALL Border Cells
    # We iterate through the wall_dirs list to color each border cell correctly
    for i, d in enumerate(border_dirs):
        b_p = border_pos[i]

        # Plot every border cell as a small dot or 'x'
        ax.scatter(b_p[0], b_p[1], color=colors[d], marker="o", s=60, alpha=0.6)

        # 4. Draw Sample Connection Lines
        # To avoid clutter, we only draw lines for every 5th or 10th border cell
        if i % 5 == 0:
            targets = np.where(direction_masks[d])[0]
            if len(targets) > 0:
                # Pick a few random RA neurons in the correct wedge
                sample_indices = np.random.choice(
                    targets, min(5, len(targets)), replace=False
                )
                for t_idx in sample_indices:
                    ax.plot(
                        [b_p[0], ra_pos[t_idx, 0]],
                        [b_p[1], ra_pos[t_idx, 1]],
                        color=colors[d],
                        alpha=0.15,
                        linewidth=0.5,
                    )

    # Add dummy points for a clean legend
    for d in range(4):
        ax.scatter([], [], color=colors[d], label=labels[d])

    ax.set_title("Full Border-to-RA Connectivity Map")
    ax.set_xlabel("X position")
    ax.set_ylabel("Y position")
    ax.legend(title="Wall Directions", loc="upper right")
    ax.set_aspect("equal")
    plt.grid(True, alpha=0.3)
    plt.show()


def plot_network_structure(net):
    """
    A cleaned, stable network visualizer that deduplicates Critics and VTs.
    """
    fig, ax = plt.subplots(figsize=(16, 10))
    ax.set_aspect("equal")
    ax.axis("off")

    # --- 1. CLASSIFY & POSITION POPULATIONS ---
    standard_top = ["input_generators", "input"]
    standard_bottom = ["output", "borders"]

    # Identify unique Critics from projections
    projections = net.params.get("projections", [])
    critics_in_projs = {p["vt"]["critic"] for p in projections if "vt" in p}

    # Hidden populations are everything else in net.pops
    all_pops = list(net.pops.keys())
    hidden_pops = [p for p in all_pops if p not in standard_top + standard_bottom]

    pos_map = {}

    # Top Layer (Y=10)
    for i, name in enumerate(standard_top):
        pos_map[name] = (np.linspace(-5, 5, len(standard_top))[i], 10)

    # Bottom Layer (Y=0)
    for i, name in enumerate(standard_bottom):
        pos_map[name] = (np.linspace(-5, 5, len(standard_bottom))[i], 0)

    # Mid Layer (Y=5): Hidden Populations + Critics
    mid_pops = hidden_pops  # Critics are already in here or will be added
    if mid_pops:
        x_positions = np.linspace(-8, 8, len(mid_pops))
        for i, name in enumerate(mid_pops):
            pos_map[name] = (x_positions[i], 5)

    structure = net.get_network_structure()

    # --- 2. RENDER POPULATIONS ---
    for name, (cx, cy) in pos_map.items():
        is_critic = name in critics_in_projs

        # Determine model/type
        pop_cfg = next(
            (p for p in net.params.get("populations", []) if p["name"] == name), {}
        )
        model_type = pop_cfg.get("model", "iaf_psc_alpha")
        if "generator" in name:
            model_type = "static_generator"
        elif name in ["input", "borders"]:
            model_type = "parrot_neuron"
        n_count = pop_cfg.get("n", net.params.get(name, {}).get("n", "N/A"))

        if name in ["input", "input_generators", "output"] and name in structure:
            # Spatial Render
            coords = np.array(structure[name]["positions"])
            scaled = coords * 4.0
            color = "#e67e22" if is_critic else "royalblue"
            ax.scatter(
                scaled[:, 0] + cx,
                scaled[:, 1] + cy,
                s=20,
                alpha=0.3,
                color=color,
                zorder=2,
            )
            label = f"{name.upper()}\n({model_type})"
            if is_critic:
                label = f"⭐ CRITIC ⭐\n{label}"
            ax.text(cx, cy + 1.8, label, ha="center", fontweight="bold", fontsize=9)
        else:
            # Data Card Render
            fcol = "#fff4e6" if is_critic else "#fdfdfd"
            ecol = "#e67e22" if is_critic else "#2c3e50"
            rect = patches.FancyBboxPatch(
                (cx - 1.8, cy - 0.8),
                3.6,
                1.6,
                boxstyle="round,pad=0.2",
                ec=ecol,
                fc=fcol,
                lw=2,
                zorder=3,
            )
            ax.add_patch(rect)
            label = f"{name.upper()}\n{model_type}\nn={n_count}"
            if is_critic:
                label = f"CRITIC\n{label}"
            ax.text(
                cx, cy, label, ha="center", va="center", fontsize=9, fontweight="bold"
            )

    # --- 3. RENDER CONNECTIONS & UNIQUE VTs ---
    # Deduplicate VT rendering
    rendered_vts = {}  # Store VT_name -> position

    # Standard implicit connections
    all_conns = projections.copy()
    if "input_generators" in net.pops:
        all_conns.append({"source": "input_generators", "target": "input"})
    if "borders" in net.pops:
        all_conns.append({"source": "borders", "target": "output"})

    for conn in all_conns:
        src, tgt = conn.get("source"), conn.get("target")
        if src not in pos_map or tgt not in pos_map:
            continue

        p1, p2 = np.array(pos_map[src]), np.array(pos_map[tgt])
        vec = p2 - p1
        dist = np.linalg.norm(vec)
        u_vec = vec / dist

        # Draw Synapse
        start, end = p1 + u_vec * 1.2, p2 - u_vec * 1.2
        ax.annotate(
            "",
            xy=end,
            xytext=start,
            arrowprops=dict(arrowstyle="-|>", color="#34495e", lw=1.5, alpha=0.4),
        )

        # Handle VT
        if "vt" in conn:
            vt_spec = conn["vt"]
            vt_name = vt_spec["name"]
            critic_name = vt_spec["critic"]

            # Position VT in the margin if not already drawn
            if vt_name not in rendered_vts:
                side = 12 if (p1[0] + p2[0]) / 2 >= 0 else -12
                # Deduplicate VT height based on index to avoid overlap
                vt_y = 5 + (len(rendered_vts) * 1.5)
                vt_pos = np.array([side, vt_y])
                rendered_vts[vt_name] = vt_pos

                # Draw VT Pentagon
                ax.plot(
                    vt_pos[0],
                    vt_pos[1],
                    "p",
                    color="gold",
                    markersize=20,
                    mec="black",
                    zorder=6,
                )
                ax.text(
                    vt_pos[0],
                    vt_pos[1] + 0.8,
                    f"VT: {vt_name}",
                    ha="center",
                    fontweight="bold",
                    fontsize=9,
                )

                # Connect Critic to VT
                if critic_name in pos_map:
                    c_pos = np.array(pos_map[critic_name])
                    ax.annotate(
                        "",
                        xy=vt_pos,
                        xytext=c_pos,
                        arrowprops=dict(
                            arrowstyle="->",
                            color="#e67e22",
                            ls=":",
                            lw=1.2,
                            connectionstyle="arc3,rad=0.1",
                        ),
                    )

            # Draw Modulation Line from unique VT to this specific synapse
            mid = start + vec * 0.5
            ax.annotate(
                "",
                xy=mid,
                xytext=rendered_vts[vt_name],
                arrowprops=dict(
                    arrowstyle="->",
                    color="gold",
                    ls="--",
                    lw=1.5,
                    alpha=0.8,
                    connectionstyle="arc3,rad=0.1",
                ),
            )

    plt.title("Stable Deduplicated Network Topology", fontsize=16, pad=30)
    plt.show()
