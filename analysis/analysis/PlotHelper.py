#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Feb  1 16:33:16 2023

Helper functions for making analysis plots.

@author: Ray Black
"""
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def read_trials_params(sim_dict, of_flag=False):
    data_dir = sim_dict['data_path']
#    master_rng_seed = str(sim_dict['master_rng_seed'])
#    main_data_dir = os.path.join(*data_dir.split('/')[0:-1])
#    fig_dir = os.path.join(main_data_dir, 'fig-' + master_rng_seed)
    fl_name = 'trials_params.dat'
    if of_flag:
        of_dir = '.'
        trials_params = pd.read_csv(os.path.join(of_dir,fl_name),sep = "\t")
    else:
        trials_params = pd.read_csv(os.path.join(data_dir,fl_name),sep = "\t")
    return trials_params
    
    
def tr_reward(tr,trials_params):
    try:
        if tr:
            trial_dummy = trials_params.loc[trials_params['trial_num']==tr]
            start_x = trial_dummy['start_x'].values[0]
            start_y = trial_dummy['start_y'].values[0]
            
            goal_x = trial_dummy['goal_x'].values[0]
            goal_y = trial_dummy['goal_y'].values[0]    
            goal_position = np.array([goal_x, goal_y])
            goal_shape = trial_dummy['goal_shape'].values[0]   
            goal_size1 = trial_dummy['goal_size1'].values[0]
            goal_size2 = trial_dummy['goal_size2'].values[0]
        else:
            start_x = 0
            start_y = 0

            goal_x = 0
            goal_y = 0

            goal_shape = None
            goal_size1 = 0
            goal_size2 = 0
    except IndexError:
        print(f'Trial reward data not found for trial {tr}!')
        raise IndexError
    tr_reward_dict = {'start_x' : start_x,
                      'start_y' : start_y,
                      'goal_x': goal_x,
                      'goal_y': goal_y,
                      'goal_shape': goal_shape,
                      'goal_size1': goal_size1,
                      'goal_size2': goal_size2,
                      }

    trials_params = trials_params.loc[trials_params['trial_num']<=tr]    
    trials_params = trials_params.drop(['trial_num'],axis=1).drop_duplicates()
    
    start_x = trials_params['start_x'].to_numpy()
    start_y = trials_params['start_y'].to_numpy()

    
    goal_x = trials_params['goal_x'].to_numpy()
    goal_y = trials_params['goal_y'].to_numpy()
    goal_shape = trials_params['goal_shape'].to_numpy()
    goal_size1 = trials_params['goal_size1'].to_numpy()
    goal_size2 = trials_params['goal_size2'].to_numpy()
    
    all_reward_dict = {'start_x' : start_x,
                      'start_y' : start_y,
                      'goal_x': goal_x,
                      'goal_y': goal_y,
                      'goal_shape': goal_shape,
                      'goal_size1': goal_size1,
                      'goal_size2': goal_size2,
                      }    


    return tr_reward_dict,all_reward_dict

'''
Adds a visual representation of the reward zone to a given ax
c: designates the chosen color (default magenta)
ax: axis to add reward zone to
tr: the trial of the associated plot; some simulations will have multiple 
    goal locations, which are active at different trial numbers.read_trials_params
sim_dict: sim parameter dict including reward zone parameters
'''


def add_goal_zone(ax, sim_dict, tr=1, c='purple', lw=1, of_flag=False):
    trials_params = read_trials_params(sim_dict, of_flag)    
    tr_reward_dict,all_reward_dict = tr_reward(tr,trials_params)
    if (tr_reward_dict['goal_shape'] == 'round'):
        goal_zone = plt.Circle((tr_reward_dict['goal_x'], 
                                tr_reward_dict['goal_y']),
                                tr_reward_dict['goal_size1'], 
                                color=c, alpha=1, fill=False,
                                linewidth=4,
                                 label='current goal zone')
        ax.add_patch(goal_zone)
    elif (tr_reward_dict['goal_shape'] == 'rect'):
        goal_x = tr_reward_dict['goal_x']
        goal_y = tr_reward_dict['goal_y']
        delta_x = tr_reward_dict['goal_size1']
        delta_y = tr_reward_dict['goal_size2']
        
        ll = (goal_x - delta_x, goal_y - delta_y) # lower left
        lr = (goal_x + delta_x, goal_y - delta_y) # lower right
        ur = (goal_x + delta_x, goal_y + delta_y) # upper right
        ul = (goal_x - delta_x, goal_y + delta_y) # upper left
            
        goal_zone = plt.Polygon([ll, lr, ur, ul], closed=True, color=c, alpha=0.1, label='Goal zone')
        ax.add_patch(goal_zone)
    for i in range(len(all_reward_dict['goal_x'])):
        if all_reward_dict['goal_shape'][i] == 'round':
            goal_zone = plt.Circle((all_reward_dict['goal_x'][i], 
                                    all_reward_dict['goal_y'][i]),
                                    all_reward_dict['goal_size1'][i], 
                                    color=c, alpha=1, fill=False, 
                                    linewidth = 2,
                                    linestyle='--',
                                    label='previous goal zone' if i == 0 else None
                                    )
        elif all_reward_dict['goal_shape'][i] == 'rect':
            goal_x = all_reward_dict['goal_x'][i]
            goal_y = all_reward_dict['goal_y'][i]
            delta_x = all_reward_dict['goal_size1'][i]
            delta_y = all_reward_dict['goal_size2'][i]
            
            ll = (goal_x - delta_x, goal_y - delta_y) # lower left
            lr = (goal_x + delta_x, goal_y - delta_y) # lower right
            ur = (goal_x + delta_x, goal_y + delta_y) # upper right
            ul = (goal_x - delta_x, goal_y + delta_y) # upper left
                            
            goal_zone = plt.Polygon([ll, lr, ur, ul], closed=True, fill=False, color=c, alpha=0.1, label=None)
        ax.add_patch(goal_zone) 

'''
Adds all goal zones without overlapping identical goal zones. Allows for
a list of goal zones to be highlighted, which is analagous to calling
add_goal_zone() for each desired trial.
'''
def add_all_goal_zones(ax, sim_dict, highlight=[], c='crimson'):

    trials_params = read_trials_params(sim_dict)
    trials_params.drop_duplicates(subset=['goal_rad', 'goal_x', 'goal_y'], inplace=True)
    
    for tr in trials_params.values:
        # First check if the trial number is in the highlight list
        if tr[0] in highlight:
            goal_zone = plt.Circle((tr[2], tr[3]), # x, y values of goal center
                            tr[1],                 # goal radius
                            color=c, alpha=0.25, fill=True,
                             label='reward zone')
        # else, don't fill it
        else:
            goal_zone = plt.Circle((tr[2], tr[3]), # x, y values of goal center
                            tr[1],                 # goal radius
                            color=c, alpha=1, fill=False, lw=2,
                             label='reward zone')
            
            
        # Check if the patch is inside the boundaries of the axis
        # This is useful when 'removing' a goal by placing it outside the
        # environment
        # Goal removal can just set radius to 0, so this isn't really necessary
        x, y = goal_zone.get_center() 
        radius = goal_zone.get_radius()
        x_boundaries = ax.get_xlim()
        y_boundaries = ax.get_ylim()
        
        if (x - radius >= x_boundaries[0] and x + radius <= x_boundaries[1] and
            y - radius >= y_boundaries[0] and y + radius <= y_boundaries[1]):
            ax.add_patch(goal_zone)  # Add the patch to the axis
        
def add_obstacles(ax, env_dict, c='k'):
    obs_dict = env_dict["environment"]["obstacles"]
    if obs_dict["flag"]:
        for center, vert, horiz in zip(obs_dict["centers"], obs_dict["vert_lengths"], obs_dict["horiz_lengths"]):
            delta_y = vert / 2. # Get the length and width 
            delta_x = horiz / 2.  # as distances from the center point
            
            ll = (center[0] - delta_x, center[1] - delta_y) # lower left
            lr = (center[0] + delta_x, center[1] - delta_y) # lower right
            ur = (center[0] + delta_x, center[1] + delta_y) # upper right
            ul = (center[0] - delta_x, center[1] + delta_y) # upper left
            
            obs_actual = plt.Polygon([ll, lr, ur, ul], closed=True, color=c, zorder=1.1) # zorder should put obstacle patches above other patches
            ax.add_patch(obs_actual)
       
        
def add_tmaze(ax, env_dict):
    maze_params = env_dict["environment"]["tmaze"]
    x_min = maze_params['xmin_position']
    x_max = maze_params['xmax_position']
    y_min = maze_params['ymin_position']
    y_max = maze_params['ymax_position']
    gaw = maze_params['goal_arm_width']
    cw = maze_params['corridor_width']
    
    ax.hlines(y_max - gaw, x_min, -cw / 2)
    ax.hlines(y_max - gaw, cw / 2, x_max)
    ax.vlines(-cw / 2, y_min, y_max - gaw)
    ax.vlines(cw / 2, y_min, y_max - gaw)
                    