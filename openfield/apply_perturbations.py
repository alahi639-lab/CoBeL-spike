#!/usr/bin/env python3

import json
import numpy as np
import os
from datetime import date
from shutil import copyfile
    

class parameter_dict():
    
    '''
    A class that extracts all keys and their corresponding values in nested
    dictionaries. This is specially useful when parameters in the parameter
    files should be updated from a perturbation file.
    
    
    Attributes
    ----------
    pert_vals: list
        list of parturbation values
    pert_keys: list
        list of parameters name whose values will change
        
    Methods
    -------
    read_key_val_pair(pert_dic):
        Extracts all keys and values from a perturbation dictionary and stores
        in the attributes.
    
    set_key_val_pair(param_dic):
         Changes all keys and values of a parameter dictionary that are mentioned
         in the attributes.
    '''
    
    def __init__(self):
        
        self.pert_vals = []
        self.pert_keys = []

    def read_key_val_pair(self, pert_dic):
        
        '''
        Extracts all keys and values from a dictionary that contains
        perturbation values for parameters used in parameter files. These
        perturbation values can be also seen as change of parameters, which is
        often used in parameter search.
        
        Input
        -----
        pert_dic : dict
            The parameter names and correspnding values as a Python dictionary.
        '''
        
        for d in pert_dic.keys():
            
            if type(pert_dic[d]) is dict:
                
                self.read_key_val_pair(pert_dic[d])
                
            else:
                
                self.pert_keys.append(d)
                self.pert_vals.append(pert_dic[d])

    def set_key_val_pair(self, param_dic):
        
        '''
        Changes all keys and values of a parameter dictionary from a "pert_keys"
        and "pert_vals" attributes extracted using "read_key_val_pair" method.
        The updated dictionary will the dictionary provided as 
        the input.
        
        
        Input
        -----
        param_dic : dict
            The parameter dictionary that will change.
            
        '''
        
        for d in param_dic.keys():
            
            if type(param_dic[d]) is dict:
                
                self.set_key_val_pair(param_dic[d])
                
            else:
                
                if d in self.pert_keys:
                
                    param_dic[d] = self.pert_vals[self.pert_keys==d]

        
with open('perturbations.json', 'r') as fl:
    pert_dic = json.load(fl)
    
pert_id = date.today().strftime('%y-%m-%d-') + pert_dic['perturbation_id']
    
with open('network_params_spikingnet.json', 'r') as fl:
    param_dic = json.load(fl)
    
with open('sim_params.json', 'r') as fl:
    sim_dic = json.load(fl)

del pert_dic['perturbation_id']
for p_d in pert_dic.keys():
    
    dic = parameter_dict()
    dic.read_key_val_pair(pert_dic[p_d])
    dic.set_key_val_pair(param_dic[p_d])
    
sim_path = sim_dic["data_path"]
sim_dic["data_path"] = os.path.join(sim_path, pert_id)


print("Creating the directory '{}' ".format(sim_dic["data_path"]) + 
      "for this set of simulations ...")
os.makedirs(sim_dic["data_path"], exist_ok=True)

print("Storing updated parameters files to the simulation directory ...")

with open(os.path.join(sim_dic["data_path"],
                       'network_params_spikingnet.json'),
          'w') as fl:
    json.dump(param_dic, fl)
    
with open(os.path.join(sim_dic["data_path"],
                       'sim_params.json'),
          'w') as fl:
    json.dump(sim_dic, fl)
    
print("Copying other parameter files ...")

par_files = ['network_params.json', 'openfield.json', 'perturbations.json']

for f in par_files:
    print('Copying {} to {} ...'.format(f, sim_dic["data_path"]))
    copyfile(os.path.join('./', f),
             os.path.join(sim_dic["data_path"], f))
    
other_files = ['create_dirs.py', 'create_grid_positions.py',
               'update_classes.py', 'update_music_file.py',
               'update_random_seed.py', 'run_sim_openfield.sh',
               'run_sim_openfield_recursive.sh', 'nest_openfield.music']

print("Copying shell, python and music scripts ...")

for f in other_files:
    print('Copying {} to {} ...'.format(f, sim_dic["data_path"]))
    copyfile(os.path.join('./', f),
             os.path.join(sim_dic["data_path"], f))