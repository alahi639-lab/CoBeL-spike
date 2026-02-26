#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import pandas as pd
import json

# Define parameters
with open('./sim_params.json', 'r') as fl:
    tmp_dict = json.load(fl)



# if Forced , rest ,explore sequences change, they should change also in the inhomogenous poisson input as well in the network

# Compute total trial number for each state type as num of phases * num of trials
total_trial_num = int(tmp_dict['Forced']["num_of_Forced_phases"] * tmp_dict['Forced']["trials_per_Forced"] +
                      tmp_dict['explore']["num_of_explore_phases"] * tmp_dict['explore']["trials_per_explore"] +
                      tmp_dict['rest']["num_of_rest_phases"] * tmp_dict['rest']["trials_per_rest"])

tmp_dict["trial_params"]["max_tr_dur"] = [0]
tmp_dict["trial_params"]["max_tr_dur"][0]= tmp_dict['explore']["max_tr_dur"]
if tmp_dict['rest']["num_of_rest_phases"] > 0.0:
    tmp_dict["trial_params"]["max_tr_dur"].append(tmp_dict['rest']["max_tr_dur"])
if tmp_dict['Forced']["num_of_Forced_phases"] > 0.0:
    tmp_dict["trial_params"]["max_tr_dur"].append(tmp_dict['Forced']["max_tr_dur"])
trial_param_dict = tmp_dict['trial_params']


tmp = {
       'trial_num' : range(1, total_trial_num+1)
       }

'''
This code translates the desired parameter sets into an explicit list of 
trial-by-trial parameters. It divides the total trials as evenly as possible
by each parameter set, which may have different lengths.
'''

phase_indexer = []
num_phases= max(int(tmp_dict['rest']["num_of_rest_phases"]),
                int(tmp_dict['Forced']["num_of_Forced_phases"] ),
                int(tmp_dict['explore']["num_of_explore_phases"]))
for i in range(num_phases):

    if tmp_dict['explore']["num_of_explore_phases"] > 0 and i < tmp_dict['explore']["num_of_explore_phases"] :
        phase_indexer += [0] * int(tmp_dict['explore']["trials_per_explore"])
        
    if tmp_dict['Forced']["num_of_Forced_phases"] > 0 and i < tmp_dict['Forced']["num_of_Forced_phases"] :
        phase_indexer += [2] * int(tmp_dict['Forced']["trials_per_Forced"])
    if tmp_dict['rest']["num_of_rest_phases"] > 0 and i <tmp_dict['rest']["num_of_rest_phases"]  :
        phase_indexer += [1] * int( tmp_dict['rest']["trials_per_rest"])

    #indexer = [i % 2 for i in range(total_trial_num)]
print(phase_indexer)
    
    
for key, param in trial_param_dict.items():
#    n = 1 if isinstance(param, str) else len(param)
    n = len(param)
    
    q = total_trial_num // n
    r = total_trial_num % n
    #Distribute parameters evenly among trials
    indexer = [x for x in range(n) for i in range(q)]
    
    tmp[key] = [param[i] for i in indexer]
    
    if key == "max_tr_dur":
        tmp[key] = [param[i] for i in phase_indexer]
    
  #  if r > 0:
   #     print(f'Trial parameters are not evenly distributed among trials! {q} parameter sets were given for {total_trial_num} trials.')
    #    tmp[key] += [param[-1] for i in range(r)]

sim_time = int(tmp_dict['Forced']["num_of_Forced_phases"] * tmp_dict['Forced']["trials_per_Forced"] * tmp_dict['Forced']["max_tr_dur"]+
               tmp_dict['explore']["num_of_explore_phases"] * tmp_dict['explore']["trials_per_explore"]*tmp_dict['explore']["max_tr_dur"] +
               tmp_dict['rest']["num_of_rest_phases"]*tmp_dict['rest']["trials_per_rest"] *tmp_dict['rest']["max_tr_dur"])
total_simtime = sim_time
tmp_dict['simtime'] = total_simtime
tmp_dict['max_num_trs'] = total_trial_num


# TODO: !parameters are becoming highly distributed!
with open('./sim_params.json', 'w+') as fl:
    json.dump(tmp_dict, fl, indent=2)


# Create DataFrame of trials
trials = pd.DataFrame(tmp)
print(trials)
# Write DataFrame to CSV file
trials.to_csv('trials_params.dat',sep="\t" ,index=False)

