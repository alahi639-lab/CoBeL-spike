#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu May 11 16:19:42 2023

@author: ghazibhy
"""
import pandas as pd
import numpy as np
import json

# Define parameters
with open('./sim_params.json', 'r') as fl:
    tmp_dict = json.load(fl)
total_trial_num = tmp_dict['max_num_trs']

# Should be easy to put this in a config file somewhere
trial_param_dict = {
        'goal_rad' : [0.3, 0.2, 0.1],
        'goal_x' : [0.8],
        'goal_y' : [0.8],
        'start_x'  : [0],
        'start_y'  : [0],
        'max_tr_dur' : [2000, 3000, 4000]
}

tmp = {
       'trial_num' : range(1, total_trial_num+1)
       }

for key, param in trial_param_dict.items():
    n = len(param)
    if n > total_trial_num:
        raise ValueError # TODO: throw error or just truncate?
        
    q = total_trial_num // n
    r = total_trial_num % n
    indexer = [x 
               for x in range(n)
               for i in range(q)]
#    print(f'INDEXER: {indexer}')
#    print(f'PARAM: {param}')
    tmp[key] = [param[i] for i in indexer]
    
    if r > 0:
        print(f'Trial parameters are not evenly distributed among trials! {n} parameter sets were given for {total_trial_num} trials.')
        raise ValueError # TODO: Just append the remainder to the first/last set
        
total_simtime = sum(tmp['max_tr_dur'], 1000)
tmp_dict['simtime'] = total_simtime

# TODO: !parameters are becoming highly distributed!
with open('./sim_params.json', 'w+') as fl:
    json.dump(tmp_dict, fl, indent=2)


# Create DataFrame of trials
trials = pd.DataFrame(tmp)

# Write DataFrame to CSV file
trials.to_csv('trials_params.dat',sep="\t" ,index=False)