import numpy as np
import pylab as plt
import json
import pandas as pd

pos = []

with open("network_params_spikingnet.json", "r") as f:
    net_dict = json.load(f)
    
num_neurons_x = net_dict['place']['spatial_prop']['ncols']
num_neurons_y = net_dict['place']['spatial_prop']['nrows']
sig_x = net_dict['place']['spatial_prop']['col_sigma']
sig_y = net_dict['place']['spatial_prop']['row_sigma']
width = net_dict['place']['spatial_prop']['width']
height = net_dict['place']['spatial_prop']['height']

rep_type = net_dict['place']['representation_type']

if rep_type is 'place':

    for i, x in enumerate(np.linspace(-width/2, width/2, num_neurons_x)):
        for j, y in enumerate(np.linspace(height/2, -height/2, num_neurons_y)):
            pos.append([x, y, sig_x, sig_y])
            
else:
    
    for i, x in enumerate(np.linspace(-width/2, -width/2 + sig_x, num_neurons_x)):
        for j, y in enumerate(np.linspace(height/2, height/2 - sig_x, num_neurons_y)):
            pos.append([x, y, sig_x, sig_y])

with open("grid_pos.json", "w") as f:
    json.dump(pos, f)
