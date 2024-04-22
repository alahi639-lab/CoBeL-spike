import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from analysis import PositionFile as pos



formats = ["pdf"]
shape = [2, 2]
plots = [
    {
        "sim_path": "../data/test/agent25/sim_params.json",
        "fig_path": "../data/test/fig-25",
        "title": "Trial 25",
        "subplot_ids": [[1, 5, 10],
                        [11, 15, 20],
                        [21, 25, 30]]
    },
    {
        "sim_path": "../data/test/agent30/sim_params.json",
        "fig_path": "../data/test/fig-30",
        "title": "Trial 30",
        "subplot_ids": [[1, 5, 10],
                        [11, 15, 20],
                        [21, 25, 30]]
    },
    {
        "sim_path": "../data/test/agent34/sim_params.json",
        "fig_path": "../data/test/fig-34",
        "title": "Trial 34",
        "subplot_ids": [[1, 5, 10],
                        [11, 15, 20],
                        [21, 25, 30]]
    },
    {
        "sim_path": "../data/test/agent38/sim_params.json",
        "fig_path": "../data/test/fig-38",
        "title": "Trial 38",
        "subplot_ids": [[1, 5, 10],
                        [11, 15, 20],
                        [21, 25, 30]]
    }
]


fig = plt.figure(figsize=(30, 30))
outer = gridspec.GridSpec(*shape, wspace=0.2, hspace=0.2)

for i in range(np.prod(shape)):
    with open(plots[i]['sim_path'], 'r') as fl:
        sim_config = json.load(fl)
    
    pos_obj = pos(data_path=sim_config['data_path'], filename='locs_time.dat', fig_path=plots[i]['fig_path'])
    pos_obj.read_pos_file()
    pos_obj.set_xy_lims()
    
    ax_outer = fig.add_subplot(outer[i])
    ax_outer.set_title(plots[i]['title'], fontsize=20, pad=20)
    ax_outer.axis('off')

    subplot_ids = np.array(plots[i]["subplot_ids"])
    inner = gridspec.GridSpecFromSubplotSpec(*subplot_ids.shape, subplot_spec=outer[i], wspace=0.1, hspace=0.1)

    for j, tr in enumerate(subplot_ids.flatten()):
        loc = None
        if j == len(subplot_ids.flatten()) - 1:
            loc = "out"
                    
        ax = plt.Subplot(fig, inner[j])
        pos_obj._create_trajectory(tr, ax, True, True, loc)
        fig.add_subplot(ax)

for frm in formats:
    fig.savefig(f"trajectories_different_trials.{frm}")
    