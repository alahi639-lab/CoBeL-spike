#!/usr/bin/env python
"""Runner for the model created in network.py.

The parameter files required for the model are "sim_params.json" and 
"network_params.json"
"""
from datetime import datetime
import json
import nest
import numpy as np
from network_separated import Network
from mpi4py import MPI  # needs to be imported after NEST
import os

comm = MPI.COMM_WORLD

with open('network_params_spikingnet_separated.json', 'r') as fl:
    net_dict = json.load(fl)

with open('sim_params_separated.json', 'r') as fl:
    sim_dict = json.load(fl)
    
with open('env_params.json', 'r') as fl:
    env_dict = json.load(fl)

net = Network(sim_dict=sim_dict, net_dict=net_dict, env_dict=env_dict)
net.setup()
comm.Barrier()
start = datetime.now()
nest.Simulate(sim_dict['simtime'])
end = datetime.now()
dt = end - start
run_time = dt.seconds + dt.microseconds / 1000000.
print('\n\nRUN TIME: {} seconds\n\n'.format(run_time))


print("SAVING CONNECTIONS")
try:
    data_dir = sim_dict['data_path']
    conns=nest.GetConnections()
    store_path=os.path.join(data_dir, "storage.dat")
    with open(store_path, "w") as store:
        #for conn in conns:
        #    store.write(*conn, nest.GetStatus(conn, keys="weight"), "\n")
        for conn in zip(conns, nest.GetStatus(conns, keys="weight")):
            store.write(str(conn[0][0])+" "+str(conn[0][1])+" "+str(conn[1])+"\n")


    print("SAVED AT", store_path)
except Exception as e:
    print("An error occurred while saving connections:", e)
