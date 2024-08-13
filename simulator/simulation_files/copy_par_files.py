#!/usr/bin/env python3

import os
from shutil import copyfile
import json

with open('parameter_sets/current_parameter/sim_params.json', 'r') as fl:
    sim_dict = json.load(fl)
master_rng_seed = str(sim_dict['master_rng_seed'])
data_dir = sim_dict['data_path']
main_data_dir = os.path.join(*data_dir.split('/')[0:-1])
fig_dir = os.path.join(main_data_dir, 'fig-' + master_rng_seed)
agent_dir = os.path.join(main_data_dir, 'agent' + master_rng_seed)

par_fl_names = [
    'parameter_sets/current_parameter/network_params_spikingnet.json',
    'parameter_sets/current_parameter/sim_params.json',
    'parameter_sets/current_parameter/env_params.json',
    'grid_pos.json',
    'parameter_sets/current_parameter/trials_params.dat'
]

target_directories = [main_data_dir, agent_dir]

for target_dir in target_directories:
    for fl_name in par_fl_names:
        fl_basename = os.path.basename(fl_name)
        print('Copying {} to {} ...'.format(fl_name, target_dir))
        copyfile(
            os.path.join('./', fl_name),
            os.path.join(target_dir, fl_basename)
        )
