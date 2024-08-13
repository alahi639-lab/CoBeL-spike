"""
this file makes the grid_pos.json file
"""
import os
import json
import numpy as np
import matplotlib.pyplot as plt
import sys
sys.path.append('../analysis/analysis/')
from PlotHelper import add_goal_zone

in_network_params = "parameter_sets/current_parameter/network_params_spikingnet.json"
in_sim_params = "parameter_sets/current_parameter/sim_params.json"
env_params = "parameter_sets/current_parameter/env_params.json"
out_all_cells = "grid_pos.json"

# Read the parameter files
with open(in_network_params, "r") as f:
    net_dict = json.load(f)
with open(in_sim_params, "r") as f:
    sim_dict = json.load(f)
with open(env_params, "r") as f:
    env_dict = json.load(f)

master_rng_seed = str(sim_dict['master_rng_seed'])
data_dir = sim_dict['data_path']
main_data_dir = os.path.join(*data_dir.split('/')[0:-1])
fig_dir = os.path.join(main_data_dir, f'fig-{master_rng_seed}')
fig_path = f'{fig_dir}/grid_poss.png'

env_type = env_dict['sim_env']

env_params = env_dict['environment'][env_type]

sim_obs_dict = env_dict['environment']['obstacles']

# Outer boundaries for the environment
xmin_pos, xmax_pos = env_params['xmin_position'], env_params['xmax_position']
ymin_pos, ymax_pos = env_params['ymin_position'], env_params['ymax_position']
outer_xlim = np.array([xmin_pos, xmax_pos])
outer_ylim = np.array([ymin_pos, ymax_pos])

# References to parameters for the different cell types
#place, grid, border = net_dict['place'], net_dict['grid'], net_dict['border']
try:
    place = net_dict['place']
except KeyError:
    place = {'num_neurons':0}
try:
    grid = net_dict['grid']
except KeyError:
    grid = {'num_neurons':0}
try:
    border = net_dict['border']
except KeyError:
    border = {'num_neurons':0}
try:
    obstacle = net_dict['obstacle']
except KeyError:
    obstacle = {'num_neurons':0}
try:
    noise = net_dict['noise']
except KeyError:
    noise = {'num_neurons':0}

# Lists to store all the different types of cells
pos, place_pos, grid_pos, border_pos, obs_pos, noise_pos = [], [], [], [], [], []

# If a grid point is outside the enviornment let its position wrap around
# essentially making the enviornment into a torus
#     ((x - xmin_pos) mod x_range)  gives a value in Z_n, n being the length/ width of the enviornment
#     this value is then shifted by the lower boundary to adapt the point to the boundaries of
#     the enviornment. This is done for x and y.
def grid_in_env(dummy: list) -> list:
    x_range, y_range = outer_xlim[1] - outer_xlim[0], outer_ylim[1] - outer_ylim[0]
    dummy[0] = ((dummy[0] - outer_xlim[0]) % x_range) + outer_xlim[0]
    dummy[1] = ((dummy[1] - outer_ylim[0]) % y_range) + outer_ylim[0]


# Check that the amount of place-cells is greater than 0
if place["num_neurons"]:
    p_neurons_x, p_neurons_y = place['cells_prop']['p_nrows'], place['cells_prop']['p_ncols']
    p_sig_x, p_sig_y = place['cells_prop']['p_row_sigma'], place['cells_prop']['p_col_sigma']
    p_rep_index = place['cells_prop']['rep_index']
    p_fr = place['cells_prop']['max_fr']
    p_width, p_height = place['spatial_prop']['width'], place['spatial_prop']['height']

    # create an evenly spaced amount of place cells over the entire enviornment
    for x in np.linspace(- p_width / 2, p_width / 2, p_neurons_x):
        if p_neurons_y == 1:
            shift = p_height/2
        else:
            shift = 0.0

        for y in np.linspace(p_height / 2, - p_height / 2, p_neurons_y):
            dummy = [float(x), float(y-shift), float(p_sig_x), float(p_sig_y), p_rep_index, p_fr]
            #pos.append(dummy)       # add to list of all cells
            place_pos.append(dummy) # add to list of place cells

# Check that the amount of grid cells is greater than 0
if grid["num_neurons"]:
    # data for the grids is given in lists, each position represents a grid
    g_nrows, g_ncols = grid['cells_prop']['g_nrows'], grid['cells_prop']['g_ncols']
    g_kappa = grid['cells_prop']['g_kappa']
    g_lambda = grid['cells_prop']['g_lambda']
    g_rep_index = grid['cells_prop']['rep_index']
    g_fr = grid['cells_prop']['max_fr']
    
    # generate a list of random coordinates inside the enviornment, these will be the start position for
    # each grid
    x_range, y_range = outer_xlim[1] - outer_xlim[0], outer_ylim[1] - outer_ylim[0]
    n_grids = len(g_nrows)
    grid_start = zip(np.random.rand(n_grids) * x_range - outer_xlim[0], np.random.rand(n_grids) * y_range - outer_ylim[0])
    
    grid_start = zip(np.random.rand(n_grids) * x_range, np.random.rand(n_grids) * y_range)

    grid_start = zip(-1+0*np.random.rand(n_grids) * 0*x_range, -1+0*np.random.rand(n_grids) * y_range)

    # Iterate though the given parameters one grid at a time
    for start, row, col, lam, kap, fr in zip(grid_start, g_nrows, g_ncols, g_lambda, g_kappa, g_fr):
        # generate the points for that grid
        for RS, y in enumerate(np.linspace(start[1], start[1] + lam * np.cos(np.pi/6), row, endpoint=False), start=1):
            for x in np.linspace(start[0], start[0] + lam, col, endpoint=False):
                x_offset = (lam / 2) / row
                dummy = [x + (x_offset * RS), y, kap, lam, 1, fr]
                # if disorder is desired then add some randomness
                if 'disorder' in grid.keys():
                    dis = grid['disorder']
                    np.random.seed(sim_dict['master_rnd_seed'] + RS)
                    dummy[0] += np.random.unifrom(-dis, dis, 2)
                grid_in_env(dummy)
                #pos.append(dummy)       # add to list of all cells
                grid_pos.append(dummy)  # add to list of grid cells

        np.random.RandomState(sim_dict['master_rng_seed'])

# Check that the amount of border cells is greater then 0
if border["num_neurons"] and border['cells_prop']['flag']:
    xmid_pos, ymid_pos = (xmin_pos + xmax_pos) / 2, (ymin_pos + ymax_pos) / 2
    b_width = border['cells_prop']['width']
    b_rep_index = border['cells_prop']['rep_index']
    b_fr = border['cells_prop']['max_fr']
    

    if env_type == 'openfield':
        # create bordercells at the corners and the centers of the edges of 
        # the environment and add them to the list of border cells. By convention, 
        # border cells should be added in a !clock-wise! order starting from the top
        border_pos.append([xmid_pos, ymax_pos, xmax_pos - b_width, b_width, b_rep_index, b_fr])
        border_pos.append([xmax_pos, ymax_pos, b_width, b_width, b_rep_index, b_fr])
        border_pos.append([xmax_pos, ymid_pos, b_width, ymax_pos - b_width, b_rep_index, b_fr])
        border_pos.append([xmax_pos, ymin_pos, b_width, b_width, b_rep_index, b_fr])
        border_pos.append([xmid_pos, ymin_pos, xmax_pos - b_width, b_width, b_rep_index, b_fr])
        border_pos.append([xmin_pos, ymin_pos, b_width, b_width, b_rep_index, b_fr])
        border_pos.append([xmin_pos, ymid_pos, b_width, ymax_pos - b_width, b_rep_index, b_fr])
        border_pos.append([xmin_pos, ymax_pos, b_width, b_width, b_rep_index, b_fr])
    elif env_type == 'tmaze':
        gaw = env_params['goal_arm_width']
        cw = env_params['corridor_width']
        y_width = ymax_pos - ymin_pos      # full width of the y axis
        block = xmax_pos - (cw / 2)  # Width of the 'blocks' on either side of the corridor
        #0
        border_pos.append([xmid_pos, ymax_pos, ymax_pos - b_width, b_width, b_rep_index, b_fr])
        #1
        border_pos.append([xmax_pos, ymax_pos, b_width, b_width, b_rep_index, b_fr])
        #2
        border_pos.append([xmax_pos, ymax_pos - (gaw/2), b_width, gaw/2 - b_width, b_rep_index, b_fr])
        #3
        border_pos.append([xmax_pos, ymax_pos - gaw, b_width, b_width, b_rep_index, b_fr])
        #4
        border_pos.append([xmax_pos - block/2 - b_width/2, ymax_pos - gaw, (block - b_width)/2, b_width, b_rep_index, b_fr])
        #5
        border_pos.append([xmax_pos - block, ymid_pos - gaw/2 + b_width/2, b_width, (y_width - gaw)/2 - b_width/2, b_rep_index, b_fr])
        #6
        border_pos.append([xmid_pos + cw/2, ymin_pos, b_width, b_width, b_rep_index, b_fr])
        #7
        border_pos.append([xmid_pos, ymin_pos, cw/2 - b_width, b_width, b_rep_index, b_fr])
        #8
        border_pos.append([xmid_pos - cw/2, ymin_pos, b_width, b_width, b_rep_index, b_fr])
        #9
        border_pos.append([xmin_pos + block, ymid_pos - gaw/2 + b_width/2, b_width, (y_width - gaw)/2 - b_width/2, b_rep_index, b_fr])
        #10
        border_pos.append([xmin_pos + block/2 + b_width/2, ymax_pos - gaw, (block - b_width)/2, b_width, b_rep_index, b_fr])
        #11
        border_pos.append([xmin_pos, ymax_pos - gaw, b_width, b_width, b_rep_index, b_fr])
        #12
        border_pos.append([xmin_pos, ymax_pos - (gaw/2), b_width, gaw/2 - b_width, b_rep_index, b_fr])
        #13
        border_pos.append([xmin_pos, ymax_pos, b_width, b_width, b_rep_index, b_fr])
    else:
        raise NotImplementedError # Only openfield and t-maze environments are possible


    
if sim_obs_dict['flag']:
    ob_width = obstacle['cells_prop']['width'] # firing field width
    ob_rep_index = obstacle['cells_prop']['rep_index']
    ob_fr = obstacle['cells_prop']['max_fr']
    for center, vert, horiz in zip(sim_obs_dict["centers"], sim_obs_dict["vert_lengths"], sim_obs_dict["horiz_lengths"]):
        delta_y = vert / 2.   # Get the length and width 
        delta_x = horiz / 2.  # as distances from the center point
        x = float(center[0])
        y = float(center[1])
        # The order these are added is important! These must also be given
        # in !clock-wise! order starting from the top
        obs_pos.append([x, y + delta_y, delta_x, ob_width, ob_rep_index, ob_fr]) # top
        obs_pos.append([x + delta_x, y, ob_width, delta_y, ob_rep_index, ob_fr]) # right
        obs_pos.append([x, y - delta_y, delta_x, ob_width, ob_rep_index, ob_fr]) # bottom
        obs_pos.append([x - delta_x, y, ob_width, delta_y, ob_rep_index, ob_fr]) # left
        border_x = (x - delta_x, x + delta_x)
        border_y = (y - delta_y, y + delta_y)

# Check that the amount of noise-cells is greater than 0
if noise["num_neurons"]:
    """[target_action
    ,+1 exc./ -1 inh.
    ,0 active after T within the trial
    ,value of T
    ,4,
    fr]"""
    noise_target_list = list(range(noise["num_neurons"])) # Maybe just count action neurons?
    noise_connect_list = [0] * noise["num_neurons"]
    noise_active_index = [noise['cells_prop']['start_trial']] * noise["num_neurons"]
    noise_active_time = [noise['cells_prop']['start_time']] * noise["num_neurons"]
    noise_index_list = [noise['cells_prop']['rep_index']] * noise["num_neurons"]
    noise_fr_list = [noise['cells_prop']['max_fr']] * noise["num_neurons"]
    # All the lists are of the same length
    noise_pos = [[noise_target_list[i], noise_connect_list[i], noise_active_index[i], 
                  noise_active_time[i], noise_index_list[i], noise_fr_list[i]] for i in range(len(noise_target_list))]
   
    
                
# Combine populations into complete list
pos = pos + place_pos
pos = pos + grid_pos
pos = pos + border_pos
pos = pos + obs_pos
pos = pos + noise_pos

# write the data from all the cells to a file
with open(out_all_cells, "w") as f:
    json.dump(pos, f)

# x and y positions of the place cells
place_posx, place_posy = [p[0] for p in place_pos], [p[1] for p in place_pos]

# x and y positions of the grid cells
grid_posx, grid_posy = [g[0] for g in grid_pos], [g[1] for g in grid_pos]

# x and y positions of the border cells
border_posx, border_posy = [b[0] for b in border_pos], [b[1] for b in border_pos]

# x and y positions of the border cells
obs_posx, obs_posy = [o[0] for o in obs_pos], [o[1] for o in obs_pos]

# visualize all the cells in a plot
#plt.figure(figsize=(18, 12), dpi=100)
fig, ax = plt.subplots()
ax.scatter(place_posx, place_posy, label=f'{len(place_pos)} Place Cells', marker='.')
ax.scatter(grid_posx, grid_posy, label=f'{len(grid_pos)} Grid Cells', marker='*')
ax.scatter(border_posx, border_posy, label=f'{len(border_pos)} Border Cells', marker='o', color='m')
ax.scatter(obs_posx, obs_posy, label=f'{len(obs_pos)} Obstacle-Border Cells', marker='s', color='r')
ax.scatter(sim_dict['trial_params']['start_x'], sim_dict['trial_params']['start_y'], label='Starting position(s)', color='g', marker='o')
ax.scatter(1.4, 1.4, label='Noise generator', color='cyan', marker='x')


add_goal_zone(ax, os.path.join('.', 'parameter_sets/current_parameter/trials_params.dat'))

ax.set_title('Location of cells')
ax.set_aspect(1)

ax.hlines(outer_ylim[0], outer_xlim[0], outer_xlim[1], color='grey', label='environment boundary')
ax.hlines(outer_ylim[1], outer_xlim[0], outer_xlim[1], color='grey')
ax.vlines(outer_xlim[0], outer_ylim[0], outer_ylim[1], color='grey')
ax.vlines(outer_xlim[1], outer_ylim[0], outer_ylim[1], color='grey')
if env_type == 'tmaze':
    gaw = env_params['goal_arm_width']
    cw = env_params['corridor_width']
    ax.hlines(ymax_pos - gaw, xmin_pos, -cw / 2)
    ax.hlines(ymax_pos - gaw, cw / 2, xmax_pos)
    ax.vlines(-cw / 2, ymin_pos, ymax_pos - gaw)
    ax.vlines(cw / 2, ymin_pos, ymax_pos - gaw)

    
ax.legend(loc='center left', bbox_to_anchor=(1, 0.5))
fig.savefig(fig_path)
#plt.show()
#print(pos)
