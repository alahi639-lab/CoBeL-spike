#!/usr/bin/env python
"""Runner for the model created in network.py.

The parameter files required for the model are "sim_params.json" and 
"network_params.json"
"""

from datetime import datetime
import json
import nest
import numpy as np
import re
import os
from network import Network
from mpi4py import MPI  # needs to be imported after NEST

comm = MPI.COMM_WORLD

with open('parameter_sets/current_parameter/network_params_spikingnet.json', 'r') as fl:
    net_dict = json.load(fl)

with open('parameter_sets/current_parameter/sim_params.json', 'r') as fl:
    sim_dict = json.load(fl)

with open('parameter_sets/current_parameter/env_params.json', 'r') as fl:
    env_dict = json.load(fl)

net = Network(sim_dict=sim_dict, net_dict=net_dict, env_dict=env_dict)
net.setup()

comm.Barrier()

start = datetime.now()
nest.Simulate(sim_dict['simtime'])
end = datetime.now()

# Define the directory where the spike data files are stored
data_dir = sim_dict['data_path']

dt = end - start
run_time = dt.seconds + dt.microseconds / 1000000.0
print(start, end)
print('\n\nRUN TIME: {} seconds\n\n'.format(run_time))
print('\n\nRUN TIME: {} seconds\n\n'.format(dt))
with open(os.path.join(data_dir,"SimulationTime.dat"),'w') as f:
    f.write(str(end - start))

# List all files in the specified directory
files = os.listdir(data_dir)

# Define a regular expression pattern to match the filenames with global ID
# It will capture the base name (before the global ID), preserve the '-0' and the file extension
pattern = re.compile(r'^(.*)-\d+-0(\..*)$')

# Loop through the files in the directory
for file in files:
    # Match files that have a global ID in their name (e.g., 'layer2-2492-0.dat')
    match = pattern.match(file)
    if match:
        # Get the base filename (without the global ID part) and the file extension
        base_filename = match.group(1)  # This will be 'layer2' for 'layer2-2492-0.dat'
        extension = match.group(2)      # This will be the file extension, e.g., '.dat'

        # Create the new filename by removing the global ID part and keeping '-0' and the extension
        new_filename = base_filename + '-0' + extension  # e.g., 'layer2-0.dat'

        # Construct full paths for old and new filenames
        old_filepath = os.path.join(data_dir, file)
        new_filepath = os.path.join(data_dir, new_filename)

        # Check if the new filename already exists and delete it if necessary
        if os.path.exists(new_filepath):
            os.remove(new_filepath)
            print(f"Deleted existing file: {new_filepath}")

        # Rename the file if the new filename is different
        if old_filepath != new_filepath:
            os.rename(old_filepath, new_filepath)
            print(f"Renamed {old_filepath} to {new_filepath}")
print("Renaming complete.")
