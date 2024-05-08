import json
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from analysis import PositionFile as pos



def createTitle(net_config):
    a_minus = net_config['place']['syn_params']['A_minus']
    sigma_pc = net_config['place']['cells_prop']['p_row_sigma']
    N_pc = net_config['place']['cells_prop']['p_nrows']
    omega_nc = net_config['noise']['cells_prop']['max_fr'] if 'noise' in net_config else 0

    group_text = f"$\sigma_{{PC}} = {sigma_pc}~$m, $N_{{PC}} = {N_pc}^2$, $\Omega_{{NC}}=${omega_nc}"

    if a_minus < 0:
        return f"Symmetric STDP\n" + group_text
    return f"Asymmetric STDP\n" + group_text
    

formats = ["pdf"]
shape = [2, 2]
plots = [
    {
        "sim_path": "../data/test/agent25/sim_params.json",
        "net_path": "../data/test/agent25/network_params_spikingnet.json",
        "fig_path": "../data/test/fig-25",
        "subplot_ids": [[1, 5, 10],
                        [11, 15, 20],
                        [21, 25, 30]]
    },
    {
        "sim_path": "../data/test/agent30/sim_params.json",
        "net_path": "../data/test/agent30/network_params_spikingnet.json",
        "fig_path": "../data/test/fig-30",
        "subplot_ids": [[1, 5, 10],
                        [11, 15, 20],
                        [21, 25, 30]]
    },
    {
        "sim_path": "../data/test/agent34/sim_params.json",
        "net_path": "../data/test/agent34/network_params_spikingnet.json",
        "fig_path": "../data/test/fig-34",
        "subplot_ids": [[1, 5, 10],
                        [11, 15, 20],
                        [21, 25, 30]]
    },
    {
        "sim_path": "../data/test/agent38/sim_params.json",
        "net_path": "../data/test/agent38/network_params_spikingnet.json",
        "fig_path": "../data/test/fig-38",
        "subplot_ids": [[1, 5, 10],
                        [11, 15, 20],
                        [21, 25, 30]]
    }
]


mpl.rcParams['xtick.labelsize'] = 16
mpl.rcParams['ytick.labelsize'] = 16 
mpl.rcParams['axes.linewidth'] = 2
linewidth = 4 
markersize = 8
trial_titlesize = 18
titlesize = 22
padding_title = 35
legendsize = 10


fig = plt.figure(figsize=(30, 30))
outer = gridspec.GridSpec(*shape, wspace=0.3, hspace=0.3)

for i in range(np.prod(shape)):
    with open(plots[i]['sim_path'], 'r') as fl:
        sim_config = json.load(fl)

    with open(plots[i]['net_path'], 'r') as fl:
        net_config = json.load(fl)
    
    
    title = createTitle(net_config)

    pos_obj = pos(data_path=sim_config['data_path'], filename='locs_time.dat', fig_path=plots[i]['fig_path'])
    pos_obj.read_pos_file()
    pos_obj.set_xy_lims()
    
    ax_outer = fig.add_subplot(outer[i])
    ax_outer.set_title(title, fontsize=titlesize, pad=padding_title)
    ax_outer.axis('off')

    subplot_ids = np.array(plots[i]["subplot_ids"])
    inner = gridspec.GridSpecFromSubplotSpec(*subplot_ids.shape, subplot_spec=outer[i], wspace=0.25, hspace=0.25)

    for j, tr in enumerate(subplot_ids.flatten()):
        loc = None
        if j == len(subplot_ids.flatten()) - 1:
            loc = "best"
                    
        ax = plt.Subplot(fig, inner[j])
        pos_obj._create_trajectory(tr=tr, ax=ax, title=f"Trial: {tr}", show_obstacle=True, legend_loc=loc, linewidth=linewidth, markersize=markersize, titlesize=trial_titlesize, legendsize=legendsize)
        fig.add_subplot(ax)

for frm in formats:
    fig.savefig(f"trajectories_different_trials.{frm}")
    