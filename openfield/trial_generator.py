#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu May 11 16:19:42 2023

@author: ghazibhy
"""
import pandas as pd
import numpy as np
<<<<<<< HEAD
import json

# Define parameters
with open('./sim_params.json', 'r') as fl:
    tmp_dict = json.load(fl)
total_trial_num = tmp_dict['max_num_trs']

=======

# Define parameters
total_trial_num = 4
>>>>>>> multiple start/goal points in one simulation
reward_rad = 0.3
reward_x_first_half = 0.5
reward_y_first_half = 0.5
reward_x_second_half = -0.5
reward_y_second_half = -0.5

# Create DataFrame of trials
trials = pd.DataFrame({
    'trial_num': np.arange(1, total_trial_num+1),
    'start_x': np.zeros(total_trial_num),
    'start_y': np.zeros(total_trial_num),
    'goal_x': np.concatenate((np.full(total_trial_num//2, reward_x_first_half), np.full(total_trial_num//2, reward_x_second_half))),
    'goal_y': np.concatenate((np.full(total_trial_num//2, reward_y_first_half), np.full(total_trial_num//2, reward_y_second_half))),
    'goal_rad': np.full(total_trial_num, reward_rad)
})

# Write DataFrame to CSV file
trials.to_csv('trials_params.dat',sep="\t" ,index=False)