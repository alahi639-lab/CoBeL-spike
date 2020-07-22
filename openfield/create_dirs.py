#!/usr/bin/env python3

'''
This python script ensures existance of the directories needed to write the 
simulation data in it. It reads from "sim_params.json". The reason we need this
is that some components need to access the directory before being created for
NEST simulation kernel.
'''

import os
import json

with open('sim_params.json', 'r') as fl:
    net_dict = json.load(fl)
    
data_dir = net_dict['data_path']

print("Creating {} if doesn't exist ...".format(data_dir))

os.makedirs(data_dir)