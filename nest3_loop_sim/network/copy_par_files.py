#!/usr/bin/env python3

import os
from shutil import copyfile
import json

with open('sim_params_separated.json', 'r') as fl:
    sim_dict = json.load(fl)
master_rng_seed = str(sim_dict['master_rng_seed'])
data_dir = sim_dict['data_path']
main_data_dir = os.path.join(*data_dir.split('/')[0:-1])
fig_dir = os.path.join(main_data_dir, 'fig-' + master_rng_seed)
agent_dir = os.path.join(main_data_dir, 'agent' + master_rng_seed)

par_fl_names = ['network_params_spikingnet_separated.json',
                'sim_params_separated.json', 'env_params.json',
                'grid_pos.json','trials_params.dat']

target_directories = [agent_dir]

for target_dir in target_directories:
    for fl_name in par_fl_names:
        print('Copying {} to {} ...'.format(fl_name, target_dir))
        copyfile(os.path.join('./', fl_name),
                 os.path.join(target_dir, fl_name))
