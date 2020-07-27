#!/usr/bin/env python3

import os
from shutil import copyfile
import json

with open('sim_params.json', 'r') as fl:
    net_dict = json.load(fl)
    
data_dir = net_dict['data_path']
main_data_dir = os.path.join(*data_dir.split('/')[0:-1])

par_fl_names = ['network_params.json',
                'network_params_spikingnet.json',
                'sim_params.json',
                'grid_pos.json']

for fl_name in par_fl_names:
    # if not os.path.exists(os.path.join(main_data_dir, fl_name)):
    print('Copying {} to {} ...'.format(fl_name, main_data_dir))
    copyfile(os.path.join('./', fl_name),
             os.path.join(main_data_dir, fl_name))
    # else:
    #     print('{} already exists!'.format(os.path.join(main_data_dir, fl_name)))