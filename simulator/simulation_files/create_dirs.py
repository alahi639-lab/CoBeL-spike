#!/usr/bin/env python3

'''
This python script ensures existance of the directories needed to write the 
simulation data in it. It reads from "sim_params.json". The reason we need this
is that some components need to access the directory before being created for
NEST simulation kernel.
'''

import os
import json
import time

# This parameter defines how long execution will pause to allow the user to
# cancel in the event that data would be overwritten
waittime = 0

with open('parameter_sets/current_parameter/sim_params.json', 'r') as fl:
    sim_dict = json.load(fl)

master_rng_seed = str(sim_dict['master_rng_seed'])
data_dir = sim_dict['data_path']
main_data_dir = os.path.join(*data_dir.split('/')[0:-1])
fig_dir = os.path.join(main_data_dir, 'fig-' + master_rng_seed)

for target_dir in [fig_dir, data_dir]:
    try:
        print("Creating {} if doesn't exist ...".format(target_dir))
        os.makedirs(target_dir)
    except FileExistsError:
        print('\033[33m') # Change text to yellow
        print("{} already exists! Existing data will be overwritten unless execution is halted!".format(target_dir))
        print('Execution will continue after {} seconds...'.format(waittime))
        print('\033[0m') # Reset text color
        time.sleep(waittime)
        print('Continuing...')
