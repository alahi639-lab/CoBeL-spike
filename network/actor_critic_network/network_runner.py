#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import json
import math
import pandas as pd
import sys
sys.path.append('actor_critic_network/')
from network import Network
import os
from simulation_runner import SimulationRunner
from action_decoder import ActionDecoder
from manage_recorders import match_filenames

with open('network_params_spikingnet.json', 'r') as fl:
    net_dict = json.load(fl)

with open('sim_params.json', 'r') as fl:
    sim_dict = json.load(fl)
    
with open('env_params.json', 'r') as fl:
    env_dict = json.load(fl)


data_path = sim_dict['data_path']
try:
    trials_data = pd.read_csv(os.path.join(data_path,'trials_params.dat'), sep="\t")
except:
    trials_data = pd.read_csv('trials_params.dat', sep="\t")
    sim_dict["data_path"] = '../'+sim_dict["data_path"]


net = Network(sim_dict=sim_dict, net_dict=net_dict, env_dict=env_dict)
net.setup()


if sim_dict['set_initial_weights']:
    print("Setting weights from previouisly saved ones")
    net.setting_initial_weights(number_succesful_trials=4,seed=sim_dict["master_rng_seed"])
    

nb_action_neurons = net_dict["action"]["num_neurons"]
speed = net_dict['action']['orientation_sel_dic']['speed']
tau = net_dict['action']['orientation_sel_dic']['tau_decay'] # Example time constant (similar to `tau` in C++)
chunk_size = 10
decay_rate = math.exp(-chunk_size / tau)  # Decay rate for exponential decay

action_runner = ActionDecoder(data_path, decay_rate, speed, nb_action_neurons)
    
sim = SimulationRunner(trials_data, env_dict, net, action_runner, data_path)
sim.simulate_trials(seed = sim_dict["master_rng_seed"])

match_filenames(data_path)