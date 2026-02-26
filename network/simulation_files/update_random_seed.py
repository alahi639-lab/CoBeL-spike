#!/usr/bin/env python3

'''
This file gets the ID of random number generator as system input argument and
updates the corresponding parameters in the corresponding parameter file. It
also creates/updates another json file to store all data paths for a simulation
session to faciliate more offline analysis.
'''

import sys
import json
import os
import datetime

# Updating the parameter file

with open('sim_params.json', 'r') as fl:
    sim_dict = json.load(fl)
des_seed = int(sys.argv[1])

start_time = datetime.datetime.now()
sim_time = start_time.strftime("%m-%d_%H:%M:%S")
sim_dict['sim_start_time'] = sim_time

sim_dict['master_rng_seed'] = des_seed
temp_fl = sim_dict['data_path'].split('agent')
sim_dict['data_path'] = temp_fl[0] + 'agent' + str(des_seed) + f'_{sim_time}'

fig_dir = os.path.join(temp_fl[0], 'fig-' + f'{des_seed}_{sim_time}')
sim_dict['fig_path'] = fig_dir

with open('sim_params.json', 'w') as fl:
    json.dump(sim_dict, fl, indent=2)

parent_data_dir = os.path.join(*sim_dict['data_path'].split('/')[0:-1])

os.makedirs(parent_data_dir, exist_ok=True)

# Creating json file that stores all data paths within a session

fl_path = os.path.join(parent_data_dir, 'data_paths.json')

if os.path.exists(fl_path):

    with open(fl_path, 'r') as fl:
        content = json.load(fl)
    content['data_path'].append(sim_dict['data_path'])
else:
    content = {'data_path': [sim_dict['data_path']]}
with open(fl_path, 'w') as fl:
    json.dump(content, fl)
