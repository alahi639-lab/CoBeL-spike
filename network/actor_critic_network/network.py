  #!/usr/bin/env python3

import nest
#import nest.topology as topp
import numpy as np
import os
import pandas as pd
from copy import deepcopy
import json
import pprint as pr
import matplotlib.pyplot as plt
from matplotlib.pyplot import cm
import math
import csv
import pickle
import random

class Network:
    """ Handles the setup of the network and
    provides functions to connect the network and devices.

    Arguments
    ---------
    sim_dict
        dictionary containing all parameters specific to the simulation
        such as the directory the data is stored in and the seeds
        (see: sim_params.json)
    net_dict
         dictionary containing all parameters specific to the neurons
         and the network (see: network_params.json)

    Keyword Arguments
    -----------------
    stim_dict (Doesn't apply here, should change accordingly!)
        dictionary containing all parameter specific to the stimulus
        (see: stimulus_params.py)
    """

    def __init__(self, sim_dict, net_dict,env_dict):

        self.sim_dict = deepcopy(sim_dict)
        self.net_dict = deepcopy(net_dict)
        self.env_dict=deepcopy(env_dict)
        self.sim_env = env_dict['sim_env']
        self.rem_zero_pop()
        self._create_dir_('data_path')
        # *:Iterating over all contents of the following expression (here is list).
        self._create_dir_('fig_path')
        self.sim_interval = [0]
        self.curr_pos = np.array([0., 0.])
        self.rat_pos = [self.curr_pos]
        self.rat_pos_all = [self.curr_pos]
        self.epsilon = 1e-4
        self._last_music_ch_id = 0
        self.data_path = self.sim_dict['data_path']
        self.fig_path = self.sim_dict['fig_path']
        self.weight_path= self.sim_dict['weight_path']
        
        self.inhomogeous_noise_times = open(os.path.join(self.data_path, 'Inhomogenous_noise.dat'), 'w')
        self.inhomogeous_noise_times.write('id\tdist_center\ttimes_array\n')       
        

    def _istest_(self, flag=False):

        if flag:
            self.data_path = self.sim_dict['data_path'] + '_test'
            self.fig_path = self.sim_dict['fig_path'] + '_test'
        else:
            self.data_path = self.sim_dict['data_path']
            self.fig_path = self.sim_dict['fig_path']
            self.weight_path= self.sim_dict['weight_path']

    def _create_dir_(self, name):

        for l in ['']: #, '_test']:
            if os.path.isdir(self.sim_dict[name] + l):
                print('Data path already exist!\n')
            else:
                os.makedirs(self.sim_dict[name] + l, exist_ok=True)
            print('Storing simualtion data in %s' % (self.sim_dict[name] + l))

    def _remove_existing_gdffiles_(self):

        done = os.system('rm ' + os.path.join(self.data_path, '*.gdf'))
        if done == 0:
            print('Existing files from previous simulations are deleted!')

    def setup_nest(self):

        """ Hands kernel parameters to the NEST-kernel.

        Resets the NEST-kernel and passes parameters to it.
        The number of seeds for the NEST-kernel is computed, based on the
        total number of MPI processes and threads of each.

        """
        nest.ResetKernel()
        master_seed = self.sim_dict['master_rng_seed']
        if nest.Rank() == 0:
            print('Master seed: %i ' % master_seed)
        nest.SetKernelStatus({'local_num_threads': self.sim_dict['local_num_threads']})
        N_tp = nest.GetKernelStatus(['total_num_virtual_procs'])[0]
        if nest.Rank() == 0:
            print('Number of total processes: %i' % N_tp)
        rng_seeds = list(range(master_seed + 1 + N_tp, master_seed + 1 + (2 * N_tp)))
        grng_seed = master_seed + N_tp
        if nest.Rank() == 0:
            print('Seeds for random number generators of virtual processes: %r' % rng_seeds)
            print('Global random number generator seed: %i' % grng_seed)
        self.pyrngs = [np.random.RandomState(s) for s in list(range(master_seed, master_seed + N_tp))]
        self.sim_resolution = self.sim_dict['sim_resolution']
        kernel_dict = {'resolution': self.sim_resolution, 'rng_seed': grng_seed, 
                       'overwrite_files': self.sim_dict['overwrite_files'], 'print_time': self.sim_dict['print_time'], }
        nest.SetKernelStatus(kernel_dict)

        if not self.sim_dict['info_message']:
            nest.set_verbosity('M_INFO')

    def rem_zero_pop(self):
        zero_list = []
        for pop in self.net_dict.keys():
            if self.net_dict[pop]['num_neurons'] == 0:
                zero_list.append(pop)
        for pop in zero_list:
            del self.net_dict[pop]
    
    
    def load_trial_data(self):
        
        self.trial_type = []
        self.max_tr_dur =[]
        self.t_inits = []

        file_path=os.path.join(self.data_path, "trials_params.dat")
        with open(file_path, "r") as f:
            reader = csv.DictReader(f, delimiter="\t")
            
            for row in reader:
                # Append each column's value to its respective list
                self.trial_type.append(row["trial_type"])
            # goal_shape.append(row["goal_shape"])
            # goal_size1.append(float(row["goal_size1"]))
            # goal_size2.append(float(row["goal_size2"]))
            # goal_x.append(float(row["goal_x"]))
                #goal_y.append(float(row["goal_y"]))
            # start_x.append(float(row["start_x"]))
                #start_y.append(float(row["start_y"]))
                self.max_tr_dur.append(float(row["max_tr_dur"]))
        t= 0
        for i in range(len(self.trial_type)):
            self.t_inits.append(t)
            t += self.max_tr_dur[i]






    def cell_center_list(self, grid_file_path, pop):

        """ Reads properties of spatial selective neurons and store the 
        coordinate of the centers of the coding space and other properties.
        These properties are firing rate, type of cell and etc.
        """
        rep_index = self.net_dict[pop]["cells_prop"]["rep_index"]
        self.cell_centers = []
        self.cell_props = []
        with open(grid_file_path, 'r') as fl:
            dummy = json.load(fl)
        for i in range(len(dummy)):
            if dummy[i][4] == rep_index:
                self.cell_centers.append(dummy[i][0:2])
                self.cell_props.append(dummy[i][2:])

    def create_pop(self, pop):
      
        par_rnd_dic = self.net_dict[pop]['mdl_par_rand']
        if self.net_dict[pop]['arange_spatial']:
            topp_dic, pop_ids = self.create_topological_pop(pop)
        else:
            topp_dic = {}
            pop_ids = nest.Create(self.net_dict[pop]['model'], self.net_dict[pop]['num_neurons'],
                                  params=self.net_dict[pop]['model_params'])

        self.pop_dict[pop]['prop_dic'] = topp_dic
        self.pop_dict[pop]['ids'] = pop_ids

        if par_rnd_dic['flag']:
            par_def = nest.GetStatus(pop_ids[0], par_rnd_dic['par'])[0]
            dev_from_def = par_rnd_dic['dev_from_def']

            par_rnd = self.pyrngs[0].uniform(par_def - dev_from_def, par_def + dev_from_def, size=len(pop_ids))
            nest.SetStatus(pop_ids, par_rnd_dic['par'], par_rnd)

        if pop == 'layer2':
            nest.SetStatus(self.pop_dict[pop]['ids'], {'tau_minus': self.net_dict['layer2']['tau_minus_EE']})
            self.id_center_l2 = nest.FindNearestElement(self.layer_l2,[0.,0.])[0]
        if pop == 'layer2_inh' :
            nest.SetStatus(self.pop_dict[pop]['ids'], {'tau_minus': self.net_dict['layer2']['tau_minus_IE']})
            self.id_center_l2_inh = nest.FindNearestElement(self.layer_l2_inh,[0.,0.])[0] 
        
        if pop == 'context':
            nb_contexts = int(self.net_dict[pop]["cells_prop"]["nb_contexts"])
            nb_neurons = int(self.net_dict[pop]['num_neurons']/nb_contexts)
            self.pop_dict[pop]['context_ids'] = []
            for i in range(nb_contexts):
                self.pop_dict[pop]['context_ids'].append(self.pop_dict[pop]['ids'][i*nb_neurons:(i+1)*nb_neurons])
            print(f"\nSplit context list: {self.pop_dict[pop]['context_ids']}\n")

        if '->' in self.net_dict[pop]['targets']:
            self.setup_neuromodulation(pop)
            
    def create_topological_pop(self, pop):
        '''
        assigns topological coordinates to the cells of the populations

        Parameters
        ----------
        pop : class 'str'
            currently is place
            TODO: there should be three different populations

        Returns
        -------
        topp_info : <class 'dict'>
            topological positions of cells in nest
        pop_ids : <class 'tuple'> 
            ID of all place, grid and border cells

        '''

        self.cell_center_list(os.path.join(self.data_path,'grid_pos.json'), pop)

        if pop == 'border' or pop == 'obstacle':
            

            layer_dict = {"positions": self.cell_centers,
                      "extent" : [self.env_dict["environment"]["openfield"]["xmax_position"]*2  + self.epsilon / 2, 
                                  self.env_dict["environment"]["openfield"]["ymax_position"] *2  + self.epsilon / 2],
#                      "center" : [0.0,0.0],
                      "elements" : self.net_dict[pop]['model'],
                      'edge_wrap': False}
            print("border_centers",self.cell_centers)
            layer = nest.Create(self.net_dict[pop]['model'],
                                params=self.net_dict[pop]['model_params'],
                                positions=nest.spatial.free(self.cell_centers))

        else:    
            layer = nest.Create(self.net_dict[pop]['model'], 
                                params=self.net_dict[pop]['model_params'], 
                                positions=nest.spatial.grid(
                                    shape=[self.net_dict[pop]["cells_prop"]["nrows"], 
                                           self.net_dict[pop]["cells_prop"]["ncols"]],
                                    extent=[self.env_dict["environment"]["openfield"]["xmax_position"]*2  + self.epsilon / 2, 
                                            self.env_dict["environment"]["openfield"]["ymax_position"] *2  + self.epsilon / 2],
                                    edge_wrap=True))

        

        #layer = topp.CreateLayer(layer_dict)
        if pop=='place':
            self.layer_pl=layer
        if pop == 'layer2':
            self.layer_l2=layer
            
        if pop == 'layer2_inh':
            self.layer_l2_inh=layer  

        if pop == 'border':
            self.layer_border =layer   
             
        pop_ids = layer.tolist()

        locations = np.array(nest.GetPosition(layer))
        #print(locations)
        topp_info = dict(layer_id=layer, positions=locations)

        self.xmin = locations[:, 0].min()
        self.xmax = locations[:, 0].max()

        self.ymin = locations[:, 1].min()
        self.ymax = locations[:, 1].max()

        self._write_id_pos_file(pop_ids, locations, pop)

        
        return topp_info, layer
        #return topp_info, pop_ids


 
        
    def Calc_Place_rates(self , x , y):
        
        num_neurons_place = self.net_dict['place']['num_neurons']
        num_points = len(x)
        rates_place_cells = np.zeros((num_neurons_place, num_points))
        x = np.array(x)
        y =np.array(y)
        #pop_ids = nest.GetNodes(self.layer_pl)[0]
        place_locs = nest.GetPosition(self.layer_pl)
        #place_locations = np.array(topp.GetPosition(pop_ids))
       # min_pl_ids = min(place_ids)

        sigma = self.net_dict['place']["cells_prop"]["p_row_sigma"] 
        max_fr = self.net_dict['place']["cells_prop"]["max_fr"]
        
        for i , n_id in enumerate(place_locs):
            place_x = place_locs[i][0]
            place_y = place_locs[i][1]
            #print(f"place_x: {place_x}")  

            distance_squared = ((x - place_x)**2 / sigma**2 + (y - place_y)**2 / sigma**2)
            temp_rate = max_fr * np.exp(-0.5 * distance_squared)/sigma / (np.sqrt(2*np.pi))

            #distance = np.sqrt((x - place_x)**2 + (y - place_y)**2)
            #temp_rate = max_fr * np.exp( - distance / sigma)
            rates_place_cells[i] = temp_rate
        
        return rates_place_cells
    
    def assign_border_firing_field_tmaze(self):
        
        width = self.net_dict["border"]["cells_prop"]["width"]
        border_locs = nest.GetPosition(self.layer_border)
        border_ids = self.layer_border.tolist()
    
        sim_env = self.env_dict["sim_env"]
        env = self.env_dict["environment"][sim_env]
    
        xmin = env["xmin_position"]
        xmax = env["xmax_position"]
        ymin = env["ymin_position"]
        ymax = env["ymax_position"]
    
        corridor_width = env["corridor_width"]
        goal_arm_height = env["goal_arm_width"]   # vertical size
    
        cxmin = -corridor_width / 2
        cxmax =  corridor_width / 2
    
        arm_bottom_y = ymax - goal_arm_height
    
        self.borders_box = []
    
        for i in range(len(border_ids)):
            x, y = border_locs[i]
    
            x_min, x_max, y_min, y_max = None, None, None, None
    
            # ───────── Corridor walls ─────────
            if x == cxmin and ymin <= y <= arm_bottom_y:
                x_min = cxmin
                x_max = cxmin + width
                y_min = ymin
                y_max = arm_bottom_y
    
            elif x == cxmax and ymin <= y <= arm_bottom_y:
                x_max = cxmax
                x_min = cxmax - width
                y_min = ymin
                y_max = arm_bottom_y
    
            elif y == ymin:
                y_min = ymin
                y_max = ymin + width
                x_min = cxmin
                x_max = cxmax
    
            # ───────── Goal arm walls ─────────
            elif y == ymax:
                y_max = ymax
                y_min = ymax - width
                x_min = xmin
                x_max = xmax
    
            elif y == arm_bottom_y and x <= cxmin:
                y_min = arm_bottom_y
                y_max = arm_bottom_y + width
                x_min = xmin
                x_max = cxmin
                
            elif y == arm_bottom_y and x >= cxmax:
                y_min = arm_bottom_y
                y_max = arm_bottom_y + width
                x_min = cxmax
                x_max = xmax
    
            elif x == xmin and arm_bottom_y <= y <= ymax:
                x_min = xmin
                x_max = xmin + width
                y_min = arm_bottom_y
                y_max = ymax
    
            elif x == xmax and arm_bottom_y <= y <= ymax:
                x_max = xmax
                x_min = xmax - width
                y_min = arm_bottom_y
                y_max = ymax
    
            # ───────── Fallback (should not happen) ─────────
            else:
                x_min = y_min = 1e6
                x_max = y_max = 1e6
    
            self.borders_box.append([
                x_min - 0.01,
                x_max + 0.01,
                y_min - 0.01,
                y_max + 0.01
            ])
    
        print("Border_boxes (T-maze)", self.borders_box)  
        
    def assign_border_firing_field(self):
        width = self.net_dict["border"]["cells_prop"]["width"]
        border_locs = nest.GetPosition(self.layer_border)
        border_ids = self.layer_border.tolist()
        
        sim_env = self.env_dict["sim_env"]
        
        if sim_env == "tmaze":
            self.assign_border_firing_field_tmaze()
            return
        
        xmin = self.env_dict["environment"][sim_env]["xmin_position"]
        xmax = self.env_dict["environment"][sim_env]["xmax_position"]
        ymin = self.env_dict["environment"][sim_env]["ymin_position"]
        ymax = self.env_dict["environment"][sim_env]["ymax_position"]
                    
        # Initialize border box list
        self.borders_box = []
        
        # Loop through border cell IDs
        for i in range(len(border_ids)):
            x, y = border_locs[i]  # Get position of the current border cell
            
            # Initialize the bounds
            x_min, x_max, y_min, y_max = None, None, None, None
            
            # Determine x bounds
            if x == xmin:
                x_min = xmin
                x_max = x_min + width
            elif x == xmax:
                x_max = xmax
                x_min = x_max - width
            
            # Determine y bounds
            if y == ymin:
                y_min = ymin
                y_max = y_min + width
            elif y == ymax:
                y_max = ymax
                y_min = y_max - width
            
            # Default case for non-corner edges
            if x_min is None:
                x_min = xmin + width
                x_max = xmax - width
            if y_min is None:
                y_min = ymin + width
                y_max = ymax - width
            
            # Append the bounding box
            self.borders_box.append([x_min-0.01, x_max+0.01, y_min - 0.01, y_max + 0.01])
        print("Border_boxes",self.borders_box)
        
    def assign_obs_firing_field(self):
        
        obs_ids = self.pop_dict['obstacle']['ids']
        obs_locs = nest.GetPosition(obs_ids)
        obs_params = self.env_dict["environment"]["obstacles"]
        
        self.obs_box = []
        for center, vert, horiz in zip(obs_params["centers"], obs_params["vert_lengths"], obs_params["horiz_lengths"]):
            
            xmin = center[0]-horiz/2
            xmax = center[0]+horiz/2
            ymin = center[1]-vert/2
            ymax = center[1]+vert/2
            
            for i in range(len(obs_ids)):
                x, y = obs_locs[i]
                
                x_min, x_max, y_min, y_max = None, None, None, None
                
                ###############################################################
                # Define firing fields from border to center of obstacle. Not sure about this
                ###############################################################
                # Determine x bounds
                if x == xmin:
                    x_min = xmin
                    x_max = x_min + horiz/2
                elif x == xmax:
                    x_max = xmax
                    x_min = x_max - horiz/2
                
                # Determine y bounds
                if y == ymin:
                    y_min = ymin
                    y_max = y_min + vert/2
                elif y == ymax:
                    y_max = ymax
                    y_min = y_max - vert/2
                
                # Default case for non-corner edges
                if x_min is None:
                    x_min = xmin
                    x_max = xmax
                if y_min is None:
                    y_min = ymin 
                    y_max = ymax
                
                # Append the bounding box
                self.obs_box.append([x_min-0.01, x_max+0.01, y_min - 0.01, y_max + 0.01])
                    
        print(f"Obstacle boxes set at {self.obs_box}")
        
    def Calc_and_set_Border_rates(self,start_t,x,y):
        
        start_t += 0.1
        num_neurons_border = self.net_dict['border']['num_neurons']
        inp_id = self.pop_dict['border']['input_id']
        rates_border_cells = self.net_dict['border']['cells_prop']['max_fr']
        #x = np.array(x)
        #y =np.array(y)
        
        for i in range(num_neurons_border):
            if x> self.borders_box[i][0] and x< self.borders_box[i][1] and y>self.borders_box[i][2] and y<self.borders_box[i][3]:
                nest.SetStatus(inp_id[i], {'rate_times': [start_t], 'rate_values': [rates_border_cells] })
            else:
                nest.SetStatus(inp_id[i], {'rate_times': [start_t], 'rate_values': [0.0] })
    
    def calc_and_set_obs_rates(self, start_t, x, y):
        
        start_t += 0.1
        num_neurons_obs = self.net_dict['obstacle']['num_neurons']
        inp_id = self.pop_dict['obstacle']['input_id']
        rates_obs_cells = self.net_dict['obstacle']['cells_prop']['max_fr']
        
        for i in range(num_neurons_obs):
            if x> self.obs_box[i][0] and x< self.obs_box[i][1] and y>self.obs_box[i][2] and y<self.obs_box[i][3]:
                nest.SetStatus(inp_id[i], {'rate_times': [start_t], 'rate_values': [rates_obs_cells] })
                print(f"Obstacle {i} fired at time {start_t}")
            else:
                nest.SetStatus(inp_id[i], {'rate_times': [start_t], 'rate_values': [0.0] })
    
    def set_context_rates(self, context_index, start_t):
        
        start_t += 0.1
        rate = self.net_dict["context"]["cells_prop"]["max_fr"]
        ids = self.pop_dict["context"]['context_ids'][context_index]
        nest.SetStatus(ids, {'rate_times':[start_t], 'rate_values':[rate]})
        
    def set_place_input_at_x(self, start_t , loc_x , loc_y,phase='explore' ):
        
        inp_id = self.pop_dict['place']['input_id']
        num_neurons_place = self.net_dict['place']['num_neurons']
        start_t += 0.1
        counter = 0
        if phase == 'explore':
            rates_place_cells = self.Calc_Place_rates([loc_x] , [loc_y])
            #if counter == 0:
             #   print("rates_place_cells",rates_place_cells )
              #  counter += 1
            for i in range(num_neurons_place): 
                nest.SetStatus(inp_id [i], {'rate_times': [start_t], 'rate_values': rates_place_cells[i] })
        elif phase== 'rest':
            for i in range(num_neurons_place): 
                nest.SetStatus(inp_id [i], {'rate_times': [start_t], 'rate_values': [0.0] })
        elif phase == 'Forced':
            rates_place_cells = self.Calc_Place_rates(loc_x , loc_y)
            for i in range(num_neurons_place): 
                rates_place_cells[i][-1] = 0 
                nest.SetStatus(inp_id[i], {'rate_times': start_t, 'rate_values': rates_place_cells[i] })

                



        #self.f_tr_loc.write('{:d}\t{:.5f}\t{:.5f}\t{:.5f}\n'.format(temp, t, path_x[i], path_y[i]))



    def set_dopamine_input_at_x(self, reaching_goal_time ,phase='explore') :
        
        if phase == 'explore' :
            inp_id = self.pop_dict['dopamine_l2']['input_id']
            nest.SetStatus(inp_id, {"spike_times": [reaching_goal_time]})

            inp_id = self.pop_dict['dopamine_l2_action']['input_id']
            nest.SetStatus(inp_id, {"spike_times": [reaching_goal_time]})


        elif phase == 'rest':    

            #### Dopaminergic neurons would only get fascillated if there is dompamin or if there is a minus b ,
            t_init = reaching_goal_time
            t_final = t_init + self.sim_dict['rest']["trials_per_rest"]*self.sim_dict['rest']["max_tr_dur"]
            T_rest_samples_Dop = np.arange( t_init+1000.0, t_final ,1700.0, dtype=float)

            print('T_rest_samples_Dop',T_rest_samples_Dop)    

            if len(T_rest_samples_Dop) >0:
                inp_id = self.pop_dict['dopamine_l2']['input_id']
                nest.SetStatus(inp_id, {"spike_times": T_rest_samples_Dop})

                inp_id = self.pop_dict['dopamine_l2_action']['input_id']
                nest.SetStatus(inp_id, {"spike_times": T_rest_samples_Dop})


    def Neuron_chain(self):
        #define masks for a set of chains

        self.length_of_the_string =6
        N_neurons_in_mask = 2
        self.number_of_neuron_chains = 2
        grid_width =2.4
        N_neuorns_layer2 = self.net_dict['layer2']['num_neurons']
        chain_arrangement = 'path'
        
        
        if chain_arrangement == 'random':
            x_chain = np.random.uniform(-1.1 ,1.1 , (self.number_of_neuron_chains , self.length_of_the_string-1))
            y_chain  = np.random.uniform(-1.1 ,1.1 , (self.number_of_neuron_chains ,self.length_of_the_string-1))
        elif chain_arrangement == 'diffusive':
            initial_theta = np.random.uniform(0 ,2*math.pi , self.number_of_neuron_chains )
            x_increment = 0.24 * np.cos(initial_theta)
            y_increment = 0.24 * np.sin(initial_theta)
            sigma_x = 0.25
            sigma_y = 0.25
            
            rows, cols = (self.number_of_neuron_chains, self.length_of_the_string-1) 
            x_chain = [[0 for i in range(cols)] for j in range(rows)] 
            y_chain = [[0 for i in range(cols)] for j in range(rows)] 
            
            #x_chain= [[0]*(self.length_of_the_string-1)]*self.number_of_neuron_chains
            # y_chain= [[0]*(self.length_of_the_string-1)]*self.number_of_neuron_chains
           
            for j in range(self.number_of_neuron_chains):
                tempx=0.0
                tempy=0.0
                for i in range(self.length_of_the_string-1):
                    tempx += np.random.normal(x_increment[j], sigma_x)
                    tempy += np.random.normal(y_increment[j], sigma_y)
                    if tempx > 1.1:
                        tempx -= 2* x_increment[j]
                    if tempy > 1.1:
                        tempy -= 2* y_increment[j]
                    if tempx < -1.1:
                        tempx += 2* x_increment[j]
                    if tempy < -1.1:
                        tempy += 2* y_increment[j]
                    x_chain[j][i] = tempx
                    y_chain[j][i] = tempy
        elif chain_arrangement == 'path':
            rows, cols = (self.number_of_neuron_chains, self.length_of_the_string-1) 
            x_chain = [[0 for i in range(cols)] for j in range(rows)] 
            y_chain = [[0 for i in range(cols)] for j in range(rows)]
            for j in range(self.number_of_neuron_chains):
                
                x_init= self.sim_dict['trial_params']['start_x'][0]
                y_init= self.sim_dict['trial_params']['start_y'][0]
        
                x_goal=self.sim_dict['trial_params']['goal_x'][0]
                y_goal=self.sim_dict['trial_params']['goal_y'][0]

                if j==0 :
                    curve_full = self.path_generator(50, 0.0 ,  x_init, y_init,x_goal ,y_goal ) 
                elif j != 0 :
                    curve_full = self.path_generator(50, 0.0 ,  x_init, y_init,x_goal ,y_goal, straight_line=True ) 
                indices = np.linspace(0, curve_full.shape[1] - 1, self.length_of_the_string, dtype=int)  # Get evenly spaced indices
                #curve_sampled = curve_full[:, indices]
                x_chain[j] = curve_full[0][indices]
                y_chain[j] = curve_full[1][indices]
               



        # print(f' xchain is :{x_chain}')
        #self.x_strings= np.append(np.array([0]),x_chain)
        #self.y_strings= np.append(np.array([0]),y_chain)
        #self.x_strings= np.append(np.zeros((self.number_of_neuron_chains ,1 )),x_chain ,axis=1)
        #self.y_strings= np.append(np.zeros((self.number_of_neuron_chains ,1) ),y_chain,axis=1)
        self.x_strings= x_chain 
        self.y_strings= y_chain
        columns_gap = np.sqrt(N_neuorns_layer2)

        # connect the neurons in each chain
        self.chain_centers=[]
        self.chain_info = []
        #weight profile
        
        Maxweight = self.net_dict['layer2']['chain_conn']['syn_spec']['weight']
        scale_factor_among_chains = 1.0
        scale_factor_along_a_chain =1.0
        rows, cols = (self.number_of_neuron_chains, self.length_of_the_string-1) 
        w_mat = [[Maxweight*pow(scale_factor_among_chains,i)*pow(scale_factor_along_a_chain,j) for i in range(cols)] for j in range(rows)] 
        #print('w_mat_in_chains',w_mat)

        neuron_ids_l2 = self.pop_dict['layer2']['ids']
        min_id_layer2= min(neuron_ids_l2.tolist())   
        max_id_layer2= max(neuron_ids_l2.tolist())  
        
        x_goal=self.sim_dict['trial_params']['goal_x'][0]
        y_goal=self.sim_dict['trial_params']['goal_y'][0]
        radius_goal = self.sim_dict['trial_params']['goal_size1'][0]
        mask_obj_at_goal = nest.CreateMask(masktype="circular",specs = {"radius": radius_goal} )
        l2_nodes_at_goal=nest.SelectNodesByMask(self.layer_l2,[x_goal,y_goal], mask_obj= mask_obj_at_goal)
        print('l2_nodes_at_goal',l2_nodes_at_goal.tolist())

        ###### if the synapses are sopaminergic in the chain then connect the volume transmitter
        orig_synmodel = deepcopy(self.net_dict['layer2']['chain_conn']["syn_spec"]["synapse_model"])
        if 'dopamine' in orig_synmodel:
            new_synmode = orig_synmodel + '_with_vt_{}'.format("chain")
            nest.CopyModel(orig_synmodel, new_synmode)
            nest.SetDefaults(new_synmode, self.net_dict["layer2"]['syn_params_internal_Dop'])
            nest.SetDefaults(new_synmode, {"volume_transmitter": self.vol_trans2})
            self.net_dict['layer2']['chain_conn']["syn_spec"]["synapse_model"] = new_synmode




        for j in range(self.number_of_neuron_chains):        
            mask = np.zeros((self.length_of_the_string, N_neurons_in_mask), dtype=np.int32)
            for i in range(self.length_of_the_string):
                id_center = nest.FindNearestElement(self.layer_l2,locations=[self.x_strings[j][i], self.y_strings[j][i]])[0]
                id_center = id_center.tolist()[0]
                
               # mask[i] = [ id_center , id_center+1, id_center-1 , id_center+columns_gap , id_center+columns_gap+1 , id_center+columns_gap-1,id_center-columns_gap, id_center-columns_gap+1, id_center-columns_gap-1]
                mask[i] = [ id_center,id_center+1,]
                #mask[i] = [ id_center , id_center+1, id_center-1 , id_center+columns_gap, id_center+columns_gap+1]
                mask[i] = [min(max_id_layer2, max(min_id_layer2, x)) for x in mask[i]]
                #print('mask1 ',mask[i] )
               # print(f'chain in layer2 ids: {mask[i]}')
                self.chain_centers.append(id_center)
            
            #nest.Connect(v_id_l2,[neuron_ids.tolist()[i] for i in sampled_neuron_ids])
            for i in range(self.length_of_the_string-1):
            #nest.Connect(mask[i].tolist() ,mask[i+1].tolist() , conn_dict_Recurrent, syn_spec= syn_dict_Recurrent)
                sampled_neuron_ids_i = [k - min_id_layer2 for k in sorted(mask[i])]
               # print(sampled_neuron_ids_i)
                sampled_neuron_ids_i1 =[k - min_id_layer2 for k in sorted(mask[i+1])]
               # print([neuron_ids_l2.tolist()[i] for i in sampled_neuron_ids_i ])


                #### CONNECTING NEURONS in THE CHAIN sequentially ####    
                for pre_neuron in mask[i]:
                    for post_neuron in mask[i + 1]:
                        # Check if there's no existing connection between the pair of neurons
                        if not nest.GetConnections(neuron_ids_l2[pre_neuron-min_id_layer2], neuron_ids_l2[post_neuron-min_id_layer2]):
                            # Establish a new connection if there's no existing connection
                            nest.Connect(neuron_ids_l2[pre_neuron-min_id_layer2], neuron_ids_l2[post_neuron-min_id_layer2], conn_spec=self.net_dict['layer2']['chain_conn']["conn_spec"],syn_spec=self.net_dict['layer2']['chain_conn']["syn_spec"])

                        conn = nest.GetConnections(neuron_ids_l2[pre_neuron-min_id_layer2], neuron_ids_l2[post_neuron-min_id_layer2])
                        conn.set(weight=w_mat[j][i])
                        conn.set(delay= 1.0)
                #nest.SetStatus(conn, {"weight": w_mat[j][i]})
                #nest.SetStatus(conn , {"delay": 5.0})
                #conn_info = nest.GetStatus(conn)
                    
                #weight = conn_info[0]['weight']
               # delay = conn_info[0]['delay']
               # print('delay2 is ',delay)

                for id_pre in  mask[i]:
                    for id_post in mask[i+1]:
                        temp= [j,i,i+1,id_pre,id_post,w_mat[j][i]]
                        self.chain_info.append(temp)

                ####### CONNECTING NEURONS in assemblies to the next one #####
                '''
                if i <= self.length_of_the_string-3 : 
                    for pre_neuron in mask[i]:
                        for post_neuron in mask[i + 2]:
                            # Check if there's no existing connection between the pair of neurons
                            if not nest.GetConnections([pre_neuron], [post_neuron]):
                                # Establish a new connection if there's no existing connection
                                nest.Connect([pre_neuron], [post_neuron], **self.net_dict['layer2']['chain_conn'])
                    
                    conn = nest.GetConnections(mask[i].tolist(),mask[i+2].tolist())
                    nest.SetStatus(conn, {"weight": w_mat[j][i]})
                    nest.SetStatus(conn, {"delay": 5.0})
                    for id_pre in  mask[i]:
                        for id_post in mask[i+2]:
                            temp= [j,i,i+2,id_pre,id_post,w_mat[j][i]]
                            self.chain_info.append(temp)
                '''


            ids_action_along_path = self.IDs_action_along_chain()
            #print(ids_action_along_path)
            Weight_Rec_Act = 30.0 
            weight_at_goal = -10.0
            Num_post_Neurons_each_side = 1
            num_ids=40
            action_ids = self.pop_dict['action']['ids']
            min_id_action= min(action_ids.tolist())  

            for i in range(self.length_of_the_string-1):    
                #### CONNECTING NEURONS OF THE CHAIN TO THE  ACTION ####

                selected_id = int(ids_action_along_path[j][i] - min_id_action)
                left_adjacent = [(selected_id - i) % num_ids for i in range(1, 1+Num_post_Neurons_each_side)]
                right_adjacent = [(selected_id + i) % num_ids for i in range(1, 1+Num_post_Neurons_each_side)]
                adjacent_ids = left_adjacent[::-1] + [selected_id] + right_adjacent
                adjacent_ids_np = [int(id) for id in adjacent_ids]
                #print(adjacent_ids_np)

                for pre_neuron in mask[i]:
                    for post_neuron in  adjacent_ids_np :    
                        conn_temp = nest.GetConnections(neuron_ids_l2[pre_neuron-min_id_layer2], action_ids[post_neuron]  )
                        nest.SetStatus(conn_temp, {"weight": Weight_Rec_Act})

           # nest.Disconnect(l2_nodes_at_goal, action_ids)
            #nest.Connect(l2_nodes_at_goal, action_ids, syn_spec={"synapse_model":'static_synapse',"weight": weight_at_goal})
            conn_temp = nest.GetConnections(l2_nodes_at_goal, action_ids)
            nest.Disconnect(conn_temp)

            nest.Connect(l2_nodes_at_goal, action_ids, syn_spec={"synapse_model": "static_synapse", "weight": weight_at_goal})
            
            #nest.SetStatus(conn_temp, {"weight": weight_at_goal})
            #print(f'connection chain to action cells : {conn_temp}')
    	
            


        self.save_chain_ids_into_file()
    
    
    def path_generator(self, num_points ,current_t, x_init, y_init,x_goal ,y_goal, Spot_Stop= False , irregular_sinusoidal = False , straight_line=False):
        
        
        p0 = np.array([x_init, y_init])
        #p2= np.array([x_goal, y_goal])
        p3= np.array([x_goal, y_goal])
        #p1 = np.array([x_init , y_max if y_init < y_goal else y_min])

        p1 = np.array([x_init + (x_goal - x_init) / 3, self.ymax if y_init < y_goal else self.ymin])
        p2 = np.array([x_goal - (x_goal - x_init) / 3, self.ymax if y_init < y_goal else self.ymin])    

        
    # Generate the curve using the parametric form of a quadratic Bézier curve
        t = np.linspace(0, 1, num_points)
        
        if not Spot_Stop and not irregular_sinusoidal and not straight_line:
            #curve = (1 - t)**2 * p0[:, np.newaxis] + 2 * (1 - t) * t * p1[:, np.newaxis] + t**2 * p2[:, np.newaxis]
            curve = ((1 - t)**3 * p0[:, np.newaxis] + 3 * (1 - t)**2 * t * p1[:, np.newaxis] + 3 * (1 - t) * t**2 * p2[:, np.newaxis] + t**3 * p3[:, np.newaxis])
        
        if straight_line:
            curve = (1-t)*p0[:, np.newaxis] + t * p3[:, np.newaxis]
        
        if irregular_sinusoidal:

            # Linear progression from start to goal
            x_curve = np.linspace(x_init, x_goal, num_points)
            #y_base = np.linspace(y_init, y_goal, num_points)
            curve_base = ((1 - t)**3 * p0[:, np.newaxis] + 3 * (1 - t)**2 * t * p1[:, np.newaxis] + 3 * (1 - t) * t**2 * p2[:, np.newaxis] + t**3 * p3[:, np.newaxis])
            y_base=curve_base[1,:]
            print("y_base:" ,y_base)
            # Add random sinusoidal variations for wandering effect
            #random_amplitude = np.random.uniform(0.1, 0.3) * abs(y_goal - y_init)  # Scale amplitude
            #random_frequency = np.random.uniform(2, 5)  # Random frequency for irregularity
            #random_phase = np.random.uniform(0, 2 * np.pi)  # Random phase shift
            
            random_amplitude = 0.5* abs(y_goal - y_init)  # Scale amplitude
            random_frequency = 3.0  # Random frequency for irregularity
            random_phase = 0.0  # Random phase shift
            y_wandering = random_amplitude * np.sin(random_frequency * t * np.pi + random_phase)

            # Blend the wandering effect while ensuring the first and last points remain at start and goal
            y_curve = y_base +  ((1 - t)**1.5) * y_wandering  # More weight on randomness at the start

            noise_std_dev = 0.1  # Standard deviation
            gaussian_noise = np.random.normal(0, noise_std_dev, size=len(t))  # Gaussian noise array
            y_curve = y_curve + gaussian_noise

            # Ensure the last point is exactly at the goal
            y_curve[-1] = y_goal

            # Ensure the first point is exactly at the start
            y_curve[0] = y_init

            # Clip values to stay within bounds
            y_curve = np.clip(y_curve, min(self.ymin, y_goal), max(self.ymax, y_goal))
            curve_x = np.array(x_curve)  
            curve_y = np.array(y_curve)
            curve = np.vstack((curve_x, curve_y))
        if Spot_Stop:
            percent_Stops = [0.10,0.15,0.20,0.05]
            percent_outside = 0.15
            self.stimulus_time_On = [[0,0] for _ in range(len(percent_Stops))] 
            # t_stop =max_tr_dur[0] * percent_Stop
            curve_x = []
            curve_y = []
            x_outside = 60.0
            y_outside = 60.0  
            t_temp = 0

            # Loop through each increasing percent_Stop
            for i, percent_Stop in enumerate(percent_Stops):
                num_stop = int(percent_Stop * num_points)
                num_out = int(percent_outside * num_points)
                
                # Ensure we don't exceed num_points
                if t_temp + num_stop > num_points:
                    num_stop = num_points - t_temp
                
                curve_x.extend([x_init] * num_stop)
                curve_y.extend([y_init] * num_stop)
                self.stimulus_time_On[i] = [current_t+t_temp*self.max_tr_dur[1]/num_points,current_t+(t_temp+num_stop)*self.max_tr_dur[1]/num_points]

                t_temp += num_stop
                if t_temp >= num_points:
                    break

                if t_temp + num_out > num_points:
                    num_out = num_points - t_temp
                curve_x.extend([x_outside] * num_out)
                curve_y.extend([y_outside] * num_out)
                t_temp += num_out
                if t_temp >= num_points:
                    break
            
            
            print("Saving the following data to pickle file:", self.stimulus_time_On)
            file_path = os.path.join(self.data_path, 'stim_time.npy')
            np.save(file_path, np.array(self.stimulus_time_On))
            print(f"Saved as NumPy file: {file_path}")
            


            curve_x = np.array(curve_x)  
            curve_y = np.array(curve_y)
            curve = np.vstack((curve_x, curve_y))
            #print('curve',curve)
        return curve


    def Auxillary_input_to_action(self):
        
        goal_directed_aux_input_action = True
        Clearing_action_start_trials = True
        if goal_directed_aux_input_action:
            ########### apply higher input to the direction of the goal to the action selection neurons in the begining of simulation
            # REMEMBER that theta 0 is (x,y)=(0,1) and the phase increases clockwise 
            act_gids = self.pop_dict['action']['ids'].tolist()
            action_dir = self.pop_dict['action']['prop_dic']['action_phase']
            min_act_gids = min(act_gids)

            deltax = self.sim_dict['trial_params']["goal_x"][0] - self.sim_dict['trial_params']["start_x"][0]
            deltay = self.sim_dict['trial_params']["goal_y"][0] - self.sim_dict['trial_params']["start_y"][0]

            path_dir = np.arctan2(deltax,deltay ) 


            #path_dir = np.mod(path_dir - np.pi/12, 2 * np.pi) 
            temp_diff = np.abs(action_dir[:, np.newaxis] - path_dir)
            closest_indices = np.argmin(temp_diff, axis=0)

            print(f'path_dir {path_dir}')
            #print(act_gids)
            to_Goal_act_gids = np.array(act_gids)[closest_indices]
        # print(f'path_act_gids : {to_Goal_act_gids}')

        
            Num_post_Neurons_each_side = 1
            num_ids=40

            selected_id = int(to_Goal_act_gids)
            left_adjacent = [(selected_id - i)  for i in range(1, 1+Num_post_Neurons_each_side)]
            right_adjacent = [(selected_id + i) for i in range(1, 1+Num_post_Neurons_each_side)]
            adjacent_ids = left_adjacent[::-1] + [selected_id] + right_adjacent
            adjacent_ids_np = [int(id) for id in adjacent_ids]
            
            
            #print(f'action_ids : {adjacent_ids_np}')
            
            
            rate_to_action = self.net_dict['action']['Aux_input']
            
            T_explore_samples = []
            
            for i , k in enumerate(self.trial_type):
                if k == 'explore':
                    t_init = self.t_inits[i]
                    t_final = t_init +self.sim_dict['explore']["max_tr_dur"]-50.0
                    T_explore_samples.append(t_init)
                    T_explore_samples.append(t_final)   

            '''
            for i in range(int(self.sim_dict['explore']["num_of_explore_phases"])):
                for j in range(int(self.sim_dict['explore']["trials_per_explore"])):
                    t_init = (i* self.sim_dict['explore']["trials_per_explore"]+j) *self.sim_dict['explore']["max_tr_dur"] + (i) * self.sim_dict['rest']["trials_per_rest"]*self.sim_dict['rest']["max_tr_dur"]
                    t_final = t_init +self.sim_dict['explore']["max_tr_dur"]-50.0
                    
                    T_explore_samples.append(t_final)
            '''    
            T_explore_samples[0] = 1.0    
            rate_to_action_vector = [float(rate_to_action ) if i % 2 == 0 else float(0.0) for i in range(int(len(T_explore_samples)))]
            
            print('T_explore_samples_goal_directed',T_explore_samples)    
            print('rate_to_action_vector',rate_to_action_vector)

            Inhom_poisson_generator_action =nest.Create("inhomogeneous_poisson_generator",n=1)
            nest.SetStatus(Inhom_poisson_generator_action, {'rate_times': T_explore_samples, 'rate_values': rate_to_action_vector})    
            
            
            #Inhom_poisson_generator_center = nest.Create("inhomogeneous_poisson_generator" , params={ "rate_times":[1000.1, 1020.1] ,"rate_values":[10.0, 0.0]})
            

            selected_action_nodes = np.sort(adjacent_ids_np)
            action_nodes = nest.NodeCollection(selected_action_nodes)
           # print(f'action_nodes : {action_nodes}')
            nest.Connect(Inhom_poisson_generator_action, action_nodes, "all_to_all", syn_spec={"weight":1.0})
        
        



        if Clearing_action_start_trials:
            ########### apply Flushing away input to all action cells  in the begining of simulation

            
            T_samples_flush =[]
            for i , k in enumerate(self.trial_type):
                t_init = 1 + self.t_inits[i]
                t_final = t_init + self.net_dict["action"]["clear_input_time"]
                T_samples_flush.append(t_init)
                T_samples_flush.append(t_final)
                if k == 'explore' or k == 'rest':
                    t_init2= t_init + self.max_tr_dur[i] - 30.0
                    t_final2= t_init2 + 29.0
                    T_samples_flush.append(t_init2)
                    T_samples_flush.append(t_final2)
            rate_to_all_action = 40000.0
            rate_to_all_action_vector = [float(rate_to_all_action ) if i % 2 == 0 else float(0.0) for i in range(int(len(T_samples_flush)))]


            '''
            T_explore_samples_flush = []
            T_Forced_samples_flush = []
            T_rest_samples_flush = []
            for i in range(int(self.sim_dict['explore']["num_of_explore_phases"])):
                for j in range(int(self.sim_dict['explore']["trials_per_explore"])):
                    t_init = 1+(i* self.sim_dict['explore']["trials_per_explore"]+j) *self.sim_dict['explore']["max_tr_dur"] + (i+1) * self.sim_dict['Forced']["trials_per_Forced"]*self.sim_dict['Forced']["max_tr_dur"] + (i) * self.sim_dict['rest']["trials_per_rest"]*self.sim_dict['rest']["max_tr_dur"]
                    t_final = t_init + self.net_dict["action"]["clear_input_time"]
                    T_explore_samples_flush.append(t_init)
                    T_explore_samples_flush.append(t_final)
                    t_init2= t_init + self.sim_dict['explore']["max_tr_dur"] - 30.0
                    t_final2= t_init2 + 29.0
                    T_explore_samples_flush.append(t_init2)
                    T_explore_samples_flush.append(t_final2)
            rate_to_all_action = 40000.0
            rate_to_all_action_vector = [float(rate_to_all_action ) if i % 2 == 0 else float(0.0) for i in range(int(len(T_explore_samples_flush)))]
            


            for i in range(int(self.sim_dict['Forced']["num_of_Forced_phases"])):
                for j in range(int(self.sim_dict['Forced']["trials_per_Forced"])):
                    t_init = (i* self.sim_dict['Forced']["trials_per_Forced"]+j) *self.sim_dict['Forced']["max_tr_dur"] + i * self.sim_dict['explore']["trials_per_explore"]*self.sim_dict['explore']["max_tr_dur"] + (i) * self.sim_dict['rest']["trials_per_rest"]*self.sim_dict['rest']["max_tr_dur"]
                    t_final = t_init + self.net_dict["action"]["clear_input_time"]
                    T_Forced_samples_flush.append(t_init)
                    T_Forced_samples_flush.append(t_final)
                    #t_init2= t_init + self.sim_dict['Forced']["max_tr_dur"] - 30.0
                    #t_final2= t_init2 + 30.0
                    #T_explore_samples_flush.append(t_init2)
                    #T_explore_samples_flush.append(t_final2)
            T_Forced_samples_flush[0] = 1.0 
            rate_to_all_action_vector2 = [float(rate_to_all_action ) if i % 2 == 0 else float(0.0) for i in range(int(len(T_Forced_samples_flush)))]  



            for i in range(int(self.sim_dict['rest']["num_of_rest_phases"])):
            
                t_init = (i+1) * self.sim_dict['Forced']["trials_per_Forced"]*self.sim_dict['Forced']["max_tr_dur"] + i * self.sim_dict['explore']["trials_per_explore"]*self.sim_dict['explore']["max_tr_dur"] + (i) * self.sim_dict['rest']["trials_per_rest"]*self.sim_dict['rest']["max_tr_dur"]
                t_final = t_init + self.net_dict["action"]["clear_input_time"]
                T_rest_samples_flush.append(t_init)
                T_rest_samples_flush.append(t_final)
            rate_to_all_action_vector_rest = [float(rate_to_all_action ) if i % 2 == 0 else float(0.0) for i in range(int(len(T_rest_samples_flush)))]      
            '''
            
            print('T_samples_flush',T_samples_flush)    
            print('rate_to_all_action_vector',rate_to_all_action_vector)
            #T_explore_samples_flush[0] = 1.0  
            Inhom_poisson_generator_action_all =nest.Create("inhomogeneous_poisson_generator",n=1)
            #Inhom_poisson_generator_action_all_Forced =nest.Create("inhomogeneous_poisson_generator",n=1)
            nest.SetStatus(Inhom_poisson_generator_action_all, {'rate_times': T_samples_flush, 'rate_values': rate_to_all_action_vector})    
            ##nest.SetStatus(Inhom_poisson_generator_action_all_Forced, {'rate_times': T_Forced_samples_flush, 'rate_values': rate_to_all_action_vector2}) 
           # nest.SetStatus(Inhom_poisson_generator_action_all_Forced, {'rate_times': T_rest_samples_flush, 'rate_values': rate_to_all_action_vector_rest})
            #Inhom_poisson_generator_center = nest.Create("inhomogeneous_poisson_generator" , params={ "rate_times":[1000.1, 1020.1] ,"rate_values":[10.0, 0.0]})
            
            nest.Connect(Inhom_poisson_generator_action_all, self.pop_dict['action']['ids'], "all_to_all", syn_spec={"weight":-10.0})
            #nest.Connect(Inhom_poisson_generator_action_all_Forced, self.pop_dict['action']['ids'], "all_to_all", syn_spec={"weight":-10.0})
            


        ########### apply input to the dopamine cells  in the rest period
        '''
        T_rest_samples_Dop= []      
        for i in range(int(self.sim_dict['explore']["num_of_explore_phases"])):
            t_init = (i+1) * self.sim_dict['explore']["trials_per_explore"]*self.sim_dict['explore']["max_tr_dur"] + i * self.sim_dict['rest']["trials_per_rest"]*self.sim_dict['rest']["max_tr_dur"]
            t_final = t_init + self.sim_dict['rest']["trials_per_rest"]*self.sim_dict['rest']["max_tr_dur"]
            t_samples = np.arange( t_init+200.0, t_final ,820.0, dtype=float)
            T_rest_samples_Dop = np.append(T_rest_samples_Dop ,t_samples)
        '''
    def reset_action_neurons(self):
        # Get the resting potential (V_rest)
        model = self.net_dict["action"]["model"]
        V_rest = nest.GetDefaults(model)["E_L"]

        # Reset the voltages of all neurons
        nest.SetStatus(self.pop_dict['action']['ids'], {"V_m": V_rest , "I_e" :0.0})

    def rest_chain_reactor(self):
        ###### apply higher noise to the start of the chain ######
        start_x= self.sim_dict['trial_params']['start_x'][0]
        start_y= self.sim_dict['trial_params']['start_y'][0]
        id_center = nest.FindNearestElement(self.layer_l2,[start_x, start_y])[0]
        columns_gap = np.sqrt(self.net_dict['layer2']['num_neurons'])
        
        

        id_center_inh = nest.FindNearestElement(self.layer_l2_inh,[start_x, start_y])[0]
        columns_gap_inh = np.sqrt(self.net_dict['layer2_inh']['num_neurons'])

        id_center = id_center.tolist()[0]
        id_center_inh = id_center_inh.tolist()[0]
        
      #  mask_around_center = [ id_center , id_center+1, id_center-1 , id_center+columns_gap , id_center+columns_gap+1 , id_center+columns_gap-1,id_center-columns_gap, id_center-columns_gap+1, id_center-columns_gap-1]
        mask_around_center = [ id_center , id_center+1, id_center-1 , id_center+columns_gap, id_center+columns_gap+1]
        mask_around_center_inh= [ id_center_inh , id_center_inh+1, id_center_inh-1 , id_center_inh+columns_gap_inh, id_center+columns_gap_inh+1]

        mask_around_center_org = self.generate_mask(id_center ,10,columns_gap)
        mask_around_center_inh_org = self.generate_mask(id_center_inh ,10,columns_gap_inh)

        mask_around_center = [int(x - min(self.layer_l2.tolist())) for x in mask_around_center_org]
        mask_around_center_inh = [int(x - min(self.layer_l2_inh.tolist())) for x in mask_around_center_inh_org]

        mask_around_center = sorted(np.unique(mask_around_center))
        mask_around_center_inh = sorted(np.unique(mask_around_center_inh ))

        T_rest_samples = []
        
        rate_center = self.net_dict['layer2']['ext_inputs']['model_params']['rate_rest'] * 0.4 
        
                        
        '''
        for i in range(int(self.sim_dict['rest']["num_of_rest_phases"])):
            t_init = 1.0 + (i+1) * self.sim_dict['Forced']["trials_per_Forced"]*self.sim_dict['Forced']["max_tr_dur"] + i * self.sim_dict['explore']["trials_per_explore"]*self.sim_dict['explore']["max_tr_dur"] + i * self.sim_dict['rest']["trials_per_rest"]*self.sim_dict['rest']["max_tr_dur"]
            t_final = t_init + self.sim_dict['rest']["trials_per_rest"]*self.sim_dict['rest']["max_tr_dur"]
            
            #t_samples = np.linspace( t_init, t_final ,5, dtype=float).round()
        '''

        for i , k in enumerate(self.trial_type):
            if k == 'rest':
                t_init = 1.0 + self.t_inits[i]
                t_final = t_init + self.sim_dict['rest']["trials_per_rest"]*self.sim_dict['rest']["max_tr_dur"]

                t_samples = np.arange( t_init, t_final-100.0 ,500.0, dtype=float)
                
                T_rest_samples.append(t_samples[0])
                times_on= [8.0*i+ 20.0 for i in range(len(t_samples))]

                for i in range(1, len(t_samples)):
                    T_rest_samples.append(T_rest_samples[-1] + times_on[i])
                    T_rest_samples.append(t_samples[i])
                T_rest_samples.append(T_rest_samples[-1] + times_on[-1])
            
        #print('t_samples ',T_rest_samples)
        T_firing_begining = T_rest_samples[0::2]
       # print('mask_around_center',mask_around_center_inh )

        synchronous_spikes = False

        if synchronous_spikes:
            spike_gen = nest.Create("spike_generator",n=1)
            nest.SetStatus(spike_gen, {"spike_times": T_firing_begining}) 
            nest.Connect(spike_gen, [self.layer_l2.tolist()[i] for i in mask_around_center] , conn_spec={'rule':"all_to_all"})
        else:
            rate_vector = [float(rate_center) if i % 2 == 0 else float(0.0) for i in range(int(len(T_rest_samples)))]
            Inhom_poisson_generator_center=nest.Create("inhomogeneous_poisson_generator",n=1)
            Inhom_poisson_generator_center_inh=nest.Create("inhomogeneous_poisson_generator",n=1)

            nest.SetStatus(Inhom_poisson_generator_center, {'rate_times': T_rest_samples, 'rate_values': rate_vector})    

            nest.Connect(Inhom_poisson_generator_center, [self.layer_l2.tolist()[i] for i in mask_around_center] , conn_spec={'rule':"all_to_all"}, syn_spec={"weight":1.0})
            
            #nest.SetStatus(Inhom_poisson_generator_center_inh, {'rate_times': T_rest_samples, 'rate_values': rate_vector})    

            #nest.Connect(Inhom_poisson_generator_center_inh, [self.layer_l2_inh.tolist()[i] for i in mask_around_center_inh], conn_spec={'rule' :"all_to_all"}, syn_spec={"weight":1.0})
            
        for i, id_n in enumerate(mask_around_center_org):
            self.inhomogeous_noise_times.write('{:d}\t{:.5f}\t{}\n'.format(int(id_n), 0.0, json.dumps(T_firing_begining)))
        
 
        
    def generate_mask(self,id_center, num_elements, columns_gap):

        mask = [id_center]  # Start with the center index
        
        # Add indices to the mask based on the pattern
        directions = [0,1, -1, columns_gap, columns_gap + 1, -columns_gap, -columns_gap - 1, 2 , -2 ,columns_gap+2,columns_gap-2,-columns_gap+1,-columns_gap-1,-columns_gap-2,-columns_gap+2,3,-3,columns_gap+3,columns_gap-3, -columns_gap-3,-columns_gap+3]
        for i, direction in enumerate(directions):
            if len(mask) >= num_elements:
                break
            mask.append(id_center + direction)
        
        # Trim the mask to the desired number of elements
        return mask[:num_elements]


    def plot_layers(self):
        fig_p = self.fig_path
        ctr_pl = nest.FindCenterElement(self.layer_pl)
        ctr_l2=nest.FindCenterElement(self.layer_l2)
        ctr_l2_inh = nest.FindCenterElement(self.layer_l2_inh)
        
        #print(ctr_l2)
        # Get all connections involving ctr_l2
        connections_to_layer2 = nest.GetConnections(ctr_l2, self.pop_dict['layer2']['ids'])
        connections_to_layer2_inh = nest.GetConnections(ctr_l2, self.pop_dict['layer2_inh']['ids'])
        conn_info = nest.GetStatus(connections_to_layer2)
        #print(conn_info)

        # Retrieve weights from connection objects

        weights_to_layer2 = [nest.GetStatus(conn, 'weight')[0] for conn in connections_to_layer2]
        #print('weights_to_layer2',weights_to_layer2)
        weights_to_layer2_inh = [nest.GetStatus(conn, 'weight')[0] for conn in connections_to_layer2_inh]

        # Calculate averages
        avg_weights_to_layer2 = sum(weights_to_layer2) / len(weights_to_layer2) if weights_to_layer2 else 0
        avg_weights_to_layer2_inh = sum(weights_to_layer2_inh) / len(weights_to_layer2_inh) if weights_to_layer2_inh else 0

        # Repeat for ctr_l2_inh
        connections_to_layer2_from_inh = nest.GetConnections(ctr_l2_inh, self.pop_dict['layer2']['ids'])
        connections_to_layer2_inh_from_inh = nest.GetConnections(ctr_l2_inh, self.pop_dict['layer2_inh']['ids'])

        weights_to_layer2_from_inh = [nest.GetStatus(conn, 'weight')[0] for conn in connections_to_layer2_from_inh]
        weights_to_layer2_inh_from_inh = [nest.GetStatus(conn, 'weight')[0] for conn in connections_to_layer2_inh_from_inh]

        avg_weights_to_layer2_from_inh = sum(weights_to_layer2_from_inh) / len(weights_to_layer2_from_inh) if weights_to_layer2_from_inh else 0
        avg_weights_to_layer2_inh_from_inh = sum(weights_to_layer2_inh_from_inh) / len(weights_to_layer2_inh_from_inh) if weights_to_layer2_inh_from_inh else 0


        self.NEE = len(weights_to_layer2)
        self.NIE = len(weights_to_layer2_inh)

        # Print results
        print("Average weights from ctr_l2 to Layer2:", avg_weights_to_layer2)
        print("number of connections from ctr_l2 to Layer2" , len(weights_to_layer2))
        print("#")
        print("Average weights from ctr_l2 to Layer2_inh:", avg_weights_to_layer2_inh)
        print("number of connections from ctr_l2 to Layer2_inh" , len(weights_to_layer2_inh))
        print("#")
        print("Average weights from ctr_l2_inh to Layer2:", avg_weights_to_layer2_from_inh)
        print("number of connections from ctr_l2_inh to Layer2 " , len(weights_to_layer2_from_inh))
        print("#")
        print("Average weights from ctr_l2_inh to Layer2_inh:", avg_weights_to_layer2_inh_from_inh)
        print("number of connections from ctr_l2_inh to Layer2_inh " , len(weights_to_layer2_inh_from_inh))

        connections_from_layer2 = nest.GetConnections( self.pop_dict['layer2']['ids'],ctr_l2)
        connections_from_layer2_inh = nest.GetConnections( self.pop_dict['layer2_inh']['ids'],ctr_l2)
        conn_info = nest.GetStatus(connections_from_layer2)
        #print(conn_info)

        # Retrieve weights from connection objects
        weights_from_layer2 = [nest.GetStatus(conn, 'weight')[0] for conn in connections_from_layer2]
        weights_from_layer2_inh = [nest.GetStatus(conn, 'weight')[0] for conn in connections_from_layer2_inh]

        # Calculate averages
        avg_weights_from_layer2 = sum(weights_from_layer2) / len(weights_from_layer2) if weights_from_layer2 else 0
        avg_weights_from_layer2_inh = sum(weights_from_layer2_inh) / len(weights_from_layer2_inh) if weights_from_layer2_inh else 0

        # Repeat for ctr_l2_inh
        connections_from_layer2_from_inh = nest.GetConnections(self.pop_dict['layer2']['ids'],ctr_l2_inh)
        connections_from_layer2_inh_from_inh = nest.GetConnections(self.pop_dict['layer2_inh']['ids'],ctr_l2_inh)

        weights_from_layer2_from_inh = [nest.GetStatus(conn, 'weight')[0] for conn in connections_from_layer2_from_inh]
        weights_from_layer2_inh_from_inh = [nest.GetStatus(conn, 'weight')[0] for conn in connections_from_layer2_inh_from_inh]

        avg_weights_from_layer2_from_inh = sum(weights_from_layer2_from_inh) / len(weights_from_layer2_from_inh) if weights_from_layer2_from_inh else 0
        avg_weights_from_layer2_inh_from_inh = sum(weights_from_layer2_inh_from_inh) / len(weights_from_layer2_inh_from_inh) if weights_from_layer2_inh_from_inh else 0





        # Print results
        print("################################################################")
        print("Average weights TO ctr_l2 from Layer2:", avg_weights_from_layer2)
        print("number of connections TO ctr_l2 from Layer2" , len(weights_from_layer2))
        print("#")
        print("Average weights TO ctr_l2 from Layer2_inh:", avg_weights_from_layer2_inh)
        print("number of connections TO ctr_l2 from Layer 2_inh" , len(weights_from_layer2_inh))
        print("#")
        print("Average weights TO ctr_l2_inh from Layer2:", avg_weights_from_layer2_from_inh)
        print("number of connections TO ctr_l2_inh from Layer 2 " , len(weights_from_layer2_from_inh))
        print("#")
        print("Average weights TO ctr_l2_inh from Layer2_inh:", avg_weights_from_layer2_inh_from_inh)
        print("number of connections TO ctr_l2_inh from Layer2_inh " , len(weights_from_layer2_inh_from_inh))
        print("#")
        balanced_Con = np.abs(avg_weights_from_layer2 * len(weights_from_layer2) * avg_weights_from_layer2_inh_from_inh *len(weights_from_layer2_inh_from_inh)) - np.abs(avg_weights_from_layer2_inh*len(weights_from_layer2_inh)*avg_weights_from_layer2_from_inh*len(weights_from_layer2_from_inh))
        print("######################################################################")
        print("balanced_direct_indirect =" ,balanced_Con  )



        fig1=nest.PlotLayer(self.layer_pl)
        nest.PlotTargets(ctr_pl,self.layer_l2,fig=fig1,
                src_size=250, tgt_color='red', tgt_size=20, mask_color='red')
        plt.savefig(fig_p+"/Place_to_l2.png")
        
        fig2=nest.PlotLayer(self.layer_l2)
        nest.PlotTargets(ctr_l2,self.layer_l2,fig=fig2,
                src_size=250, tgt_color='red', tgt_size=20, mask_color='red')
        #first chain connection
        '''
        color = cm.rainbow(np.linspace(0, 1, self.number_of_neuron_chains))
        for j in range ( self.number_of_neuron_chains):
            for i in range(self.length_of_the_string):        
                id_center_temp = topp.FindNearestElement(self.layer_l2,locations=[self.x_strings[j][i], self.y_strings[j][i]])       
                topp.PlotTargets(id_center_temp,self.layer_l2,fig=fig2, src_size=250, tgt_color=color[j] , tgt_size=20, mask_color='blue')
        '''          
        if "context" in self.pop_dict.keys():
            colors = ['orange', 'yellow']
            context_ids_split = self.pop_dict["context"]['context_ids']
            for i, context_ids in enumerate(context_ids_split):
                
                conns = nest.GetConnections(source=context_ids)
                targets = nest.GetStatus(conns, "target")
                # Keep only targets that belong to layer_l2
                layer_ids = self.layer_l2.tolist()
                context_targets_l2 = list(set(targets).intersection(layer_ids))
    
                # Use already-stored positions instead of nest.GetPosition
                all_positions = self.pop_dict['layer2']['prop_dic']['positions']  # numpy array of [x,y]
                min_l2_id = min(layer_ids)
                
                target_x = [all_positions[t - min_l2_id][0] for t in context_targets_l2]
                target_y = [all_positions[t - min_l2_id][1] for t in context_targets_l2]
                
                fig2.axes[0].scatter(target_x, target_y, c=colors[i], s=30, zorder=5, label=f'Targets Context {i}')
            fig2.axes[0].legend()
        
        plt.savefig(fig_p+"/l2_l2.png")
        
        fig3 = nest.PlotLayer(self.layer_l2_inh)
        nest.PlotTargets(ctr_l2_inh,self.layer_l2,fig=fig3,
                src_size=250, tgt_color='red', tgt_size=20, mask_color='red')
        nest.PlotTargets(ctr_l2_inh,self.layer_l2_inh,fig=fig3,
                src_size=250, tgt_color='black', tgt_size=20, mask_color='black')
        plt.savefig(fig_p+"/l2inh_l2.png")
        
        
        fig4 = nest.PlotLayer(self.layer_l2)
        nest.PlotTargets(ctr_l2,self.layer_l2,fig=fig4,
                src_size=250, tgt_color='red', tgt_size=20, mask_color='red')
        nest.PlotTargets(ctr_l2,self.layer_l2_inh,fig=fig4,
                src_size=250, tgt_color='black', tgt_size=20, mask_color='black')
        plt.savefig(fig_p+"/l2_l2inh.png")
        
                
    def setup_neuromodulation(self, pop):
        # IT is called in CREAT_POP for the dopaminergic neurons  and connect them through the Vol_trans to the STDP_dopamine synapses
        pre_pop = self.net_dict[pop]['targets'].split('->')[0]
        post_pop = self.net_dict[pop]['targets'].split('->')[1]
        #print(post_pop)
        '''
        if pre_pop == 'layer2' and post_pop == 'action':
            if self.net_dict[pre_pop]['num_neurons'] > 0:
                orig_synmodel = deepcopy(self.net_dict[pre_pop]['trg_conn']['syn_spec']['model'])
        
            if 'dopamine' in orig_synmodel:
                vol_trans = nest.Create('volume_transmitter', 1)
                nest.Connect(self.pop_dict[pop]['ids'], vol_trans)
                new_synmode = orig_synmodel + '_with_vt_{}'.format(pop)
                nest.CopyModel(orig_synmodel, new_synmode, {'vt': vol_trans[0]})
                nest.SetDefaults(new_synmode, self.net_dict[pre_pop]['syn_params'])
                self.net_dict[pre_pop]['trg_conn']['syn_spec']['model'] = new_synmode
                        
        elif pre_pop == 'layer2' and post_pop == 'layer2':
            if self.net_dict[pre_pop]['num_neurons'] > 0:
                orig_synmodel = deepcopy(self.net_dict[pre_pop]['conn_dict_EE']['synapse_model'])
            if 'dopamine' in orig_synmodel:
                vol_trans2 = nest.Create('volume_transmitter', 1)
                nest.Connect(self.pop_dict[pop]['ids'], vol_trans2)
                new_synmode = orig_synmodel + '_with_vt_{}'.format(pop)
                nest.CopyModel(orig_synmodel, new_synmode, {'vt': vol_trans2[0]})
                nest.SetDefaults(new_synmode, self.net_dict[pre_pop]['syn_params_internal_Dop'])
                self.net_dict[pre_pop]['conn_dict_EE']['synapse_model'] = new_synmode
        '''
        if pre_pop == 'layer2' and post_pop == 'action':
            if self.net_dict[pre_pop]['num_neurons'] > 0:
                orig_synmodel = deepcopy(self.net_dict[pre_pop]['trg_conn']['syn_spec']['synapse_model'])
        
            if 'dopamine' in orig_synmodel:
                self.vol_trans = nest.Create('volume_transmitter', 1)
                nest.Connect(self.pop_dict[pop]['ids'], self.vol_trans)
                new_synmode = orig_synmodel + '_with_vt_{}'.format(pop)
                
                nest.CopyModel(orig_synmodel, new_synmode)
                nest.SetDefaults(new_synmode, self.net_dict[pre_pop]['syn_params_to_action_DOP'])
                nest.SetDefaults(new_synmode, {"volume_transmitter": self.vol_trans})
                self.net_dict[pre_pop]['trg_conn']['syn_spec']['synapse_model'] = new_synmode
                        
        elif pre_pop == 'layer2' and post_pop == 'layer2':
            if self.net_dict[pre_pop]['num_neurons'] > 0:
                orig_synmodel = deepcopy(self.net_dict[pre_pop]['conn_dict_EE']['synapse_model'])
            if 'dopamine' in orig_synmodel:
                self.vol_trans2 = nest.Create('volume_transmitter', 1)
                nest.Connect(self.pop_dict[pop]['ids'], self.vol_trans2)
                new_synmode = orig_synmodel + '_with_vt_{}'.format(pop)
                nest.CopyModel(orig_synmodel, new_synmode)
                nest.SetDefaults(new_synmode, self.net_dict[pre_pop]['syn_params_internal_Dop'])
                nest.SetDefaults(new_synmode, {"volume_transmitter": self.vol_trans2})

                self.net_dict[pre_pop]['conn_dict_EE']['synapse_model'] = new_synmode


            if 'dopamine' in self.net_dict[pre_pop]['conn_dict_IE']['synapse_model']:
                orig_synmodel = deepcopy(self.net_dict[pre_pop]['conn_dict_IE']['synapse_model'])
            if 'dopamine' in orig_synmodel:
                self.vol_trans4 = nest.Create('volume_transmitter', 1)
                nest.Connect(self.pop_dict[pop]['ids'], self.vol_trans4)
                new_synmode = orig_synmodel + '_with_vt_E_to_I{}'.format(pop)
                nest.CopyModel(orig_synmodel, new_synmode, {"volume_transmitter": self.vol_trans4})
                nest.SetDefaults(new_synmode, self.net_dict[pre_pop]['syn_params_internal_Dop_IE'])
                self.net_dict[pre_pop]['conn_dict_IE']['synapse_model'] = new_synmode  

                
    def _write_id_pos_file(self, ids, pos, pop):

        f_id = open(os.path.join(self.data_path, pop + 'ID_pos.dat'), 'w')
        f_id.write('id\tx\ty\tTauxLamBox\tTauyKapBoy\trep_type\tmax_fr\n')

        for idx, nid in enumerate(ids):
            f_id.write('{}\t{}\t{}\t{}\t{}\t{}\t{}\n'.format(nid, pos[idx, 0], pos[idx, 1], self.cell_props[idx][0],
                                                             self.cell_props[idx][1], self.cell_props[idx][2],
                                                             self.cell_props[idx][3]))

        f_id.close()

    def connect_populations(self, pop):

        par_rnd_dic = self.net_dict[pop]['trg_conn_rnd']
      
        if par_rnd_dic['flag'] and pop != 'place' and pop != 'layer2_inh':
            
            # self.net_dict[pop]['trg_conn']['syn_spec']['weight'] = {'distribution': par_rnd_dic['dist'], 
            #                                                         'mu': float(self.net_dict[pop]['trg_conn']['syn_spec']['weight']), 
            #                                                         'sigma': par_rnd_dic['std']}
            self.net_dict[pop]['trg_conn']['syn_spec']['weight'] = nest.random.normal(
                                mean= float(self.net_dict[pop]['trg_conn']['syn_spec']['weight']), 
                                std= par_rnd_dic['std'])
            
            
        trg = self.net_dict[pop]['targets']
                
        #CONNECT ACtion to Action and LAYER2 TO ACTION
        if trg == 'action':
            print(f"{pop} connecting to action")
            ##if no dopami
            '''
            if pop == "layer2" :
                nest.CopyModel(self.net_dict[pop]['trg_conn']['syn_spec']['model'], 'custom_stdp_synapse_L2_Action', self.net_dict[pop]["syn_params_to_action_STDP"])
                self.net_dict[pop]['trg_conn']['syn_spec']['model'] = 'custom_stdp_synapse_L2_Action'	
            '''
           # nest.Connect(self.pop_dict[pop]['ids'], self.pop_dict[trg]['ids'])
            ################# Fix this connections from layer2 to action 
            nest.Connect(self.pop_dict[pop]['ids'], self.pop_dict[trg]['ids'],
                         conn_spec=self.net_dict[pop]['trg_conn']["conn_spec"],
                         syn_spec=self.net_dict[pop]['trg_conn']["syn_spec"] )
            
        
        
        if pop == "context" and self.net_dict[pop]['trg_conn']['conn_spec']['rule']=='one_to_one':
            inp_ids = self.pop_dict[pop]["ids"].tolist()
            trg_ids = self.pop_dict[trg]['ids'].tolist()
            random.seed(self.sim_dict['master_rng_seed'])
            trg_ids = random.sample(trg_ids, self.net_dict[pop]["num_neurons"])
            context_l2_ids = []
            for inp_id, targ_id in zip(inp_ids, trg_ids):
                nest.Connect(nest.NodeCollection([inp_id]), nest.NodeCollection([targ_id]), **self.net_dict[pop]['trg_conn'])
                context_l2_ids.append([inp_id, targ_id])
            
            with open(os.path.join(self.data_path,'context_trg.pkl'), 'wb') as f:
                pickle.dump(context_l2_ids, f)
            
        #CONNECT PLACE CELLS TO LAYER2:
        if pop=='place' and self.net_dict[pop]["trg_conn"]["conn_spec"]["rule"]=="spatial":
            
           
            # Average number of neurons in the mask of radius R with Gaussian Kernel is N(R) = (pi* sigma^2 / d^2) ( 1- exp(-R^2/sigma^2) 
            # Sparser connection from place to layer2 : lower sigma and higher mask radius ( very high sigma , pi*(R/d)^2 and very high R , pi*(sigma/d)^2)
            print("%%%%%%%%%place connecting to layer2%%%%%%%%")
            N_P_l2 = 20
            sigma=0.2
            d= 2.4 / np.sqrt(self.net_dict['layer2']['num_neurons'])
            #Radius = np.sqrt( -1* pow(sigma ,2)*np.log(1 - N_P_l2 * pow(d,2)/(np.pi* pow(sigma,2))))
            conndict = {'connection_type':'divergent',
	    				'mask': {'circular': {'radius': self.net_dict[pop]['trg_conn']['conn_spec']['mask']['circular']['radius']}},
	    				'kernel': {'gaussian': {'p_center': self.net_dict[pop]['trg_conn']['conn_spec']['kernel']['gaussian']['p_center'], 'sigma': self.net_dict[pop]['trg_conn']['conn_spec']['kernel']['gaussian']['sigma']}},
                        'synapse_model':self.net_dict[pop]['trg_conn']['syn_spec']['synapse_model'],
                        'weights': {'gaussian': {'p_center': self.net_dict[pop]['trg_conn']['syn_spec']['max_weight'], 'sigma': 0.15}}
	    				} 

            cdict = {'rule': 'pairwise_bernoulli',
                    'p': nest.spatial_distributions.gaussian(
                        nest.spatial.distance, 
                        std=self.net_dict[pop]['trg_conn']['conn_spec']['kernel']['gaussian']['sigma']),
                    'mask': {'circular': {'radius': self.net_dict[pop]['trg_conn']['conn_spec']['mask']['circular']['radius']}}
                    }
            sdict = {'synapse_model':self.net_dict[pop]['trg_conn']['syn_spec']['synapse_model'] , 
                     'weight': self.net_dict[pop]['trg_conn']['syn_spec']['max_weight']* nest.spatial_distributions.gaussian(
                         nest.spatial.distance, mean=0.0, std=0.3)}


            nest.Connect(self.layer_pl,self.layer_l2,cdict,sdict)


        # CONNECT LAYER2 TO LAYER2 AND TO LAYER2_INH
        elif pop=="layer2": 
            

            balanced_condition = False
            WEE = self.net_dict[pop]['conn_dict_EE']['weights'] #60.0 #30.0
            REE = self.net_dict[pop]['conn_dict_EE']['mask']['circular']['radius'] #0.2
            WEI = self.net_dict['layer2_inh']['conn_dict_EI']['weights'] #-30.0
            RIE = self.net_dict[pop]['conn_dict_IE']['mask']['circular']['radius'] #0.2
            #REI = self.net_dict['layer2_inh']['conn_dict_EI']['mask']['circular']['radius'] #0.4
            WIE= self.net_dict[pop]['conn_dict_IE']['weights'] #40.0
            
            radii_Coef = self.net_dict['layer2']['conn_dict_EE']['radii_Coef']
            weight_Coef = self.net_dict['layer2']['conn_dict_EE']['weight_Coef']

            # WEE = 60.0 #30.0
            # REE = 0.2
            # WEI = -30.0
            # REI = 0.4
            # WIE= 40.0
            # RIE = 0.2
            # WII = -30.0
            
            if balanced_condition:
                WII = WEI
                RII = np.sqrt((WEI * WIE *  pow( REI ,2) * pow(RIE ,2)) / ( WII*WEE* pow(REE,2)))
                conn_dict_II = {'connection_type': 'divergent',
                         'kernel': {'gaussian':{'p_center': 1.,'sigma': 0.2}},
                         'mask': {'circular': {'radius': RII}},
                         'allow_autapses': False,'synapse_model':"static_synapse",
                         'weights':WII}
            else:
                conn_dict_II = self.net_dict['layer2_inh']['conn_dict_II']
            
            
            
            # Changing the parameters of the STDP Model if needed
            #nest.CopyModel(self.net_dict[pop]['conn_dict_EE']['synapse_model'], 'custom_stdp_synapse_L2', self.net_dict[pop]["syn_params_internal_STDP"])
            
           # self.net_dict[pop]['conn_dict_EE']['synapse_model'] = 'custom_stdp_synapse_L2'


 
            #EXC to EXC
            conn_dict_EE = self.net_dict[pop]['conn_dict_EE']
            conn_dict_IE = self.net_dict[pop]['conn_dict_IE']
            cdictEE ={'rule': 'pairwise_bernoulli',
                    'p': nest.spatial_distributions.gaussian(nest.spatial.distance, std=conn_dict_EE['kernel']['gaussian']['sigma']),
                    'mask': {'circular': {'radius': conn_dict_EE['mask']['circular']['radius'] *radii_Coef}},
                    "allow_autapses": False
                    }
            if conn_dict_EE["weights"]["spatial"]:
                syndictEE = {'synapse_model':conn_dict_EE['synapse_model'] ,
                         'weight': conn_dict_EE["weights"]["gaussian"]["p_center"]*nest.spatial_distributions.gaussian(nest.spatial.distance, mean=0.0, std=conn_dict_EE["weights"]["gaussian"]["sigma"])}
            else:
                syndictEE = {'synapse_model':conn_dict_EE['synapse_model'] ,
                         'weight':  nest.random.normal( mean=conn_dict_EE["weights"]["mean"]*weight_Coef, std=conn_dict_EE["weights"]["std"])}  
            #nest.spatial_distributions.gaussian(nest.spatial.distance, mean=conn_dict_EE["weights"]["gaussian"]["p_center"], std=conn_dict_EE["weights"]["gaussian"]["sigma"]
   

            cdictIE ={'rule': 'pairwise_bernoulli',
                    'p': nest.spatial_distributions.gaussian(nest.spatial.distance, std=conn_dict_IE['kernel']['gaussian']['sigma']),
                    'mask': {'circular': {'radius': conn_dict_IE['mask']['circular']['radius']*radii_Coef}},
                    "allow_autapses": False
                    }
            if conn_dict_IE["weights"]["spatial"]:
                syndictIE = {'synapse_model':conn_dict_IE['synapse_model'] ,
                         'weight':  conn_dict_IE["weights"]["gaussian"]["p_center"]*nest.spatial_distributions.gaussian(nest.spatial.distance, mean=0.0, std=conn_dict_IE["weights"]["gaussian"]["sigma"])}
            else:
                syndictIE = {'synapse_model':conn_dict_IE['synapse_model'] ,
                         'weight':  nest.random.normal( mean=conn_dict_IE["weights"]["mean"]*weight_Coef, std=conn_dict_IE["weights"]["std"])}             
            print("%%%%%%%%  layer2 connecting to layer2 %%%%%%%%")
            nest.Connect(self.layer_l2,self.layer_l2,cdictEE , syndictEE )

            connections = nest.GetConnections(self.layer_l2, self.layer_l2)
            weights = nest.GetStatus(connections, keys='weight')
           
   
            #EXC to INH
            conn_dict_IE = self.net_dict[pop]['conn_dict_IE']

            print("%%%%%%%%  layer2 connecting to layer2_inh %%%%%%%%")
            nest.Connect(self.layer_l2,self.layer_l2_inh,cdictIE , syndictIE )           
            #INH to EXC

            self.net_dict['layer2_inh']['conn_dict_II']["mask"]["doughnut"]["outer_radius"] *= radii_Coef
            self.net_dict['layer2_inh']['conn_dict_EI']["mask"]["doughnut"]["outer_radius"] *= radii_Coef

            conn_dict_II = self.net_dict['layer2_inh']['conn_dict_II']
            conn_dict_EI = self.net_dict['layer2_inh']['conn_dict_EI']


            cdictII ={'rule': 'pairwise_bernoulli',
                    'p': nest.spatial_distributions.gaussian(nest.spatial.distance, std=conn_dict_II['kernel']['gaussian']['sigma']),
                    'mask': conn_dict_II["mask"],
                    "allow_autapses": False
                    }
            if conn_dict_II["weights"]["spatial"]:
                syndictII = {'synapse_model':conn_dict_II['synapse_model'] ,
                         'weight': conn_dict_II["weights"]["gaussian"]["p_center"]*nest.spatial_distributions.gaussian(nest.spatial.distance, mean=0.0, std=conn_dict_II["weights"]["gaussian"]["sigma"])} 
            else:
                syndictII = {'synapse_model':conn_dict_II['synapse_model'] ,
                         'weight':  nest.random.normal( mean=conn_dict_II["weights"]["mean"]*weight_Coef, std=conn_dict_II["weights"]["std"])}


            cdictEI ={'rule': 'pairwise_bernoulli',
                    'p': nest.spatial_distributions.gaussian(nest.spatial.distance, std=conn_dict_EI['kernel']['gaussian']['sigma']),
                    'mask': conn_dict_EI["mask"],
                    "allow_autapses": False
                    }
            if conn_dict_EI["weights"]["spatial"]:
                syndictEI = {'synapse_model':conn_dict_EI['synapse_model'] ,
                         'weight': conn_dict_EI["weights"]["gaussian"]["p_center"]*nest.spatial_distributions.gaussian(nest.spatial.distance, mean=0.0, std=conn_dict_EI["weights"]["gaussian"]["sigma"]) }
            else:
                syndictEI = {'synapse_model':conn_dict_EI['synapse_model'] ,
                         'weight':  nest.random.normal( mean=conn_dict_EI["weights"]["mean"]*weight_Coef, std=conn_dict_EI["weights"]["std"])}


            print("%%%%%%%%  layer2_inh connecting to layer2 %%%%%%%%")
            nest.Connect(self.layer_l2_inh,self.layer_l2,cdictEI , syndictEI )    
            #INH-INH
            print("%%%%%%%%  layer2_inh connecting to layer2_inh %%%%%%%%")
            nest.Connect(self.layer_l2_inh,self.layer_l2_inh,cdictII , syndictII )
            
        elif trg!='action' and ('->' not in trg) and pop not in ['place', 'layer2', 'layer2_inh', 'action', 'context']:
            nest.Connect(
                self.pop_dict[pop]['ids'],
                trg_ids = self.pop_dict[trg]['ids'],
                conn_spec=self.net_dict[pop]['trg_conn']["conn_spec"],
                syn_spec=self.net_dict[pop]['trg_conn']["syn_spec"] 
            )


    def create_connect_input(self, pop):

        #if pop == 'layer2' and self.net_dict[pop]['theta_input'] :
        if not self.net_dict[pop]['ext_inputs']:
            print("No external inputs to connect")
            return
        
        if pop == 'layer2' or pop == 'action' or pop=='layer2_inh':
            inp = self.net_dict[pop]['ext_inputs']
            weight_ext = inp['model_params']['weights_input']
            # inhomogneous input to layer2: different noise level for rest and exploration
            if inp['model']== "inhomogeneous_poisson_generator":
                if not self.sim_dict['fixed_trial_time']:
                    print("THE POISSON GENERATOR WILL NOT WORK WITH VARIABLE TRIAL TIME!")
                    quit()
                else:
                    explore_len=self.sim_dict["trial_params"]['max_tr_dur'][0]
                    try : 
                        rest_len=self.sim_dict["trial_params"]['max_tr_dur'][1]
                    except:
                        rest_len = 0.0
                    try:
                        Forced_len=self.sim_dict["trial_params"]['max_tr_dur'][2]
                    except:
                        Forced_len = 0.0
                    full_times_list =[]
                    full_values_list=[]
                    full_values_list_inh=[]
                    tmp2= 0.1
                    
                indexer = []
                
                
                for i ,k in enumerate(self.trial_type):
                    if k == 'Forced':
                        indexer += [2]
                    if k == 'rest':
                        indexer += [1]
                    if k == 'explore':
                        indexer += [0]
                '''
                for i in range(int(self.sim_dict['rest']["num_of_rest_phases"])):
                    if int(self.sim_dict['Forced']["num_of_Forced_phases"]) > 0 :
                        indexer += [2] * int(self.sim_dict['Forced']["trials_per_Forced"])
                    indexer += [1] * int(self.sim_dict['rest']["trials_per_rest"])    
                    if int(self.sim_dict['explore']["num_of_explore_phases"]) > 0 :
                        indexer += [0] * int(self.sim_dict['explore']["trials_per_explore"])
                '''   
                    
                for i in indexer:
                    if i == 2:
                        full_times_list.append(float(tmp2))
                        tmp2 += Forced_len
                        full_values_list.append(float(inp['model_params']['rate_explore']))
                        full_values_list_inh.append(float(inp['model_params']['rate_inh_explore']))
                    elif i==1:
                        full_times_list.append(float(tmp2 + 10.0))
                        tmp2 += rest_len
                        full_values_list.append(float(inp['model_params']['rate_rest']))
                        full_values_list_inh.append(float(inp['model_params']['rate_inh_rest']))
                    elif i == 0:
                        full_times_list.append(float(tmp2 + 1.0))
                        tmp2 += explore_len
                        full_values_list.append(float(inp['model_params']['rate_explore']))
                        full_values_list_inh.append(float(inp['model_params']['rate_inh_explore']))
                
                if self.net_dict[pop]['inp_conn']['conn_spec']['rule'] == 'all_to_all':
                    inp_id = nest.Create("inhomogeneous_poisson_generator", n = 1)
                    inp_id_inh  = nest.Create("inhomogeneous_poisson_generator", n = 1)
                else:              
                    inp_id = nest.Create("inhomogeneous_poisson_generator", n = len(self.pop_dict[pop]['ids']))
                    inp_id_inh = nest.Create("inhomogeneous_poisson_generator", n = len(self.pop_dict[pop]['ids']))


                nest.SetStatus(inp_id, {'rate_times': full_times_list, 'rate_values': full_values_list}) 
                nest.SetStatus(inp_id_inh, {'rate_times': full_times_list, 'rate_values': full_values_list_inh}) 
                print(f'pop{pop}times{full_times_list} and rates{full_values_list}')
                nest.Connect(inp_id, self.pop_dict[pop]['ids'], self.net_dict[pop]['inp_conn']['conn_spec']['rule'],{"weight": weight_ext})        
                nest.Connect(inp_id_inh, self.pop_dict[pop]['ids'], self.net_dict[pop]['inp_conn']['conn_spec']['rule'],{"weight": -1*weight_ext})  
        
        
        
        elif pop == 'place' and int(self.sim_dict['explore']["num_of_explore_phases"]) > 0 :
                inp_id = nest.Create("inhomogeneous_poisson_generator", n = len(self.pop_dict[pop]['ids']))
                nest.Connect(inp_id, self.pop_dict[pop]['ids'], self.net_dict[pop]['inp_conn']['conn_spec']['rule'])
                #self.set_place_input_at_x( t=0.0,action= 0.0 )


        elif pop == 'place' and int(self.sim_dict['explore']["num_of_explore_phases"]) == 0 :  
                inp_id = nest.Create("inhomogeneous_poisson_generator", n = len(self.pop_dict[pop]['ids']))
                nest.Connect(inp_id, self.pop_dict[pop]['ids'], self.net_dict[pop]['inp_conn']['conn_spec']['rule'])


         #   t_final_rest= self.sim_dict['rest']["trials_per_rest"]*self.sim_dict['rest']["max_tr_dur"]             
          #  t_samples_rest = np.linspace( 1.0, t_final_rest, 50, dtype=float)
           # pos_x_rest = self.sim_dict["trial_params"]["start_x"][1]
            #pos_y_rest = self.sim_dict["trial_params"]["start_y"][1]
            #for i ,t in enumerate(t_samples_rest):
             #   self.f_tr_loc.write('{:d}\t{:.5f}\t{:.5f}\t{:.5f}\n'.format(1, t, pos_x_rest, pos_y_rest))
        elif pop == 'border' or pop == 'obstacle':
                inp_id = nest.Create("inhomogeneous_poisson_generator", n = len(self.pop_dict[pop]['ids']))
                nest.Connect(inp_id, self.pop_dict[pop]['ids'], self.net_dict[pop]['inp_conn']['conn_spec']['rule'])           



        elif '->' in self.net_dict[pop]['targets']:
            #to set to fire for a short time period after reaching goal, which is at the end of Forced trial here:
            if self.net_dict['place']['forced_path'] == 'Forced' or self.net_dict['place']['forced_path'] == 'Mixed' :
                Forced_len = self.sim_dict["trial_params"]['max_tr_dur'][2]
                explore_len = self.sim_dict["trial_params"]['max_tr_dur'][0]
                total_rest_len = self.sim_dict["trial_params"]['max_tr_dur'][1] * self.sim_dict['rest']["trials_per_rest"]
                total_explore_len= self.sim_dict["trial_params"]['max_tr_dur'][0] * self.sim_dict['explore']["trials_per_explore"]
                #dopamine_times_list_tmp = []
                dopamine_times_list=[]
                start_explore = 0.0
                rate_dopamine = 2000.0
                
                for i , k in enumerate(self.trial_type):
                    if k == 'Forced':
                        buffer = 10.0
                        temp_t = self.t_inits[i] + self.max_tr_dur[i] - buffer
                        dopamine_times_list.append(temp_t )
                '''
                for i in range(int(self.sim_dict['explore']["num_of_explore_phases"])):
                    temp_t = [(i+1)*Forced_len+start_explore  for i in range(int(self.sim_dict['Forced']["trials_per_Forced"]))] 
                    dopamine_times_list_tmp.extend(temp_t )
                    start_explore += temp_t[-1] + total_rest_len +total_explore_len
                #print(dopamine_times_list_tmp)
                '''
               
               # for elem in dopamine_times_list_tmp:
                  #  dopamine_times_list.append(elem)

                #rate_vector = [float(rate_dopamine) if i % 2 == 0 else float(0.0) for i in range(int(len(dopamine_times_list)))]
                
                #inp_id = nest.Create("inhomogeneous_poisson_generator", n = 1)
                #nest.SetStatus(inp_id, {'rate_times': dopamine_times_list , 'rate_values': rate_vector }) 
                inp_id = nest.Create("spike_generator", n = 1)
                
                nest.SetStatus(inp_id , {"spike_times": dopamine_times_list})
                
                nest.Connect(inp_id, self.pop_dict[pop]['ids'], self.net_dict[pop]['inp_conn']['conn_spec']['rule']) 
            else:
                inp_id = nest.Create("spike_generator", n = 1)
               # print("connecing spike generator to the dopamin neuron")
                nest.Connect(inp_id, self.pop_dict[pop]['ids'], self.net_dict[pop]['inp_conn']['conn_spec']['rule']) 
                #self.set_dopamine_input_at_x( x,y)

        self.pop_dict[pop]['input_id'] = inp_id

       # elif self.net_dict[pop]['ext_inputs']:
        #    inp = self.net_dict[pop]['ext_inputs']
       #     params=inp['model_params']
       #     if self.net_dict[pop]['inp_conn']['conn_spec']['rule'] == 'one_to_one':
       #         inp_id = nest.Create(inp['model'], len(self.pop_dict[pop]['ids']), params=params)
       #     else:
       #         inp_id = nest.Create(inp['model'], 1 , params=params)
#
        #    self.pop_dict[pop]['input_id'] = inp_id
        #    nest.Connect(inp_id, self.pop_dict[pop]['ids'], self.net_dict[pop]['inp_conn']['conn_spec']['rule'])        

            
    def update_placecells_fr(self):

        spatial_sig = 0.2
        avg_fr = self.net_dict['place']['spatial_prop']['max_fr']

        ids = self.pop_dict['place']['input_id']
        pos = self.pop_dict['place']['prop_dic']['positions']

        fr_vec = np.array(pos) - np.array(self.curr_pos).reshape(1, 2).repeat(len(ids), axis=0)
        fr_vec = avg_fr * np.exp(-(fr_vec ** 2).sum(axis=1) / (spatial_sig ** 2))

        for idx, val in enumerate(fr_vec):
            nest.SetStatus([ids[idx]], {'rate': val})
  
    def assign_action(self):

        a0 = self.net_dict['action']['orientation_sel_dic']['mov_step']
        N = len(self.pop_dict['action']['ids'])
        dir_angle = np.linspace(0, np.pi * 2 * (1 - 1 / N), N)
        action = np.vstack((np.sin(dir_angle), np.cos(dir_angle)))
        self.pop_dict['action']['prop_dic']['action_vec'] = action
        self.pop_dict['action']['prop_dic']['action_phase'] = dir_angle

        self._write_id_phase_to_file()

    def _write_id_phase_to_file(self):

        fl_id = open(os.path.join(self.data_path, 'actionID_dir.dat'), 'w')
        fl_id.write('id\tx\ty\n')

        action_dir = self.pop_dict['action']['prop_dic']['action_vec']

        node_collection = self.pop_dict['action']['ids']
        neuron_ids = node_collection.tolist()

        for idx, n_id in enumerate(neuron_ids):
            # Assuming action_dir[0, idx] and action_dir[1, idx] contain data for each neuron
            fl_id.write('{}\t{}\t{}\n'.format(n_id, action_dir[0, idx], action_dir[1, idx]))


       # for idx, n_id in enumerate(self.pop_dict['action']['ids']):
        #    fl_id.write('{}\t{}\t{}\n'.format(n_id, action_dir[0, idx], action_dir[1, idx]))

        fl_id.close()


    def compute_act_pop_wmat(self, scale=1):

        print('Connection weights got stronger %f folds.' % scale)

        psi = self.net_dict['action']['orientation_sel_dic']['exp_coef']
        winh = self.net_dict['action']['orientation_sel_dic']['winh']
        wexc = self.net_dict['action']['orientation_sel_dic']['wexc']
        N = len(self.pop_dict['action']['ids'])

        dir_angle = self.pop_dict['action']['prop_dic']['action_phase'].reshape(-1, 1)
        '''
        w_phase_dep = np.exp(psi * np.cos(dir_angle.repeat(N, axis=1) - dir_angle.T.repeat(N, axis=0)))
        w_phase_dep[np.arange(N), np.arange(N)] = 0
        w_phase_dep = w_phase_dep / w_phase_dep.sum(axis=1)[0]
        self.w_mat_action = winh / N + wexc * w_phase_dep
        self.w_mat_action[np.arange(N), np.arange(N)] = 0
        self.w_mat_action = self.w_mat_action * scale
        '''
        self.psi = self.net_dict['action']['orientation_sel_dic']['exp_coef']
        self.winh = self.net_dict['action']['orientation_sel_dic']['winh']
        self.wexc = self.net_dict['action']['orientation_sel_dic']['wexc']
        self.scale = self.net_dict['action']['orientation_sel_dic']['scale']
        # Ring connections_new

        phase_diff = dir_angle - dir_angle.T

        phase_diff = (phase_diff + np.pi) % (2 * np.pi) - np.pi  # Ensure phase_diff is in [-pi, pi]

        # Apply Gaussian-based weight profile (similar to a normal distribution)
        w_phase_dep = np.exp(-0.5 * (phase_diff / self.psi) ** 2)
        self.w_mat_action = self.winh / N + self.wexc * w_phase_dep
        np.fill_diagonal(self.w_mat_action, 0)
        self.w_mat_action *= self.scale
        print("first line of w_mat_action",self.w_mat_action[0])

    def IDs_action_along_chain(self):
        # REMEMBER that theta 0 is (x,y)=(0,1) and the phase increases clockwise 
        act_gids = self.pop_dict['action']['ids']
        action_dir = self.pop_dict['action']['prop_dic']['action_phase']
        min_act_gids = min(act_gids.tolist())
        path_act_gids= np.zeros((self.number_of_neuron_chains, self.length_of_the_string -1 )) 
        for j in range(self.number_of_neuron_chains):
            tempx = self.x_strings[j]
            tempy = self.y_strings[j]
            path_dir = np.arctan2(tempx[1:]-tempx[0:-1],tempy[1:]-tempy[0:-1] ) 
            path_dir = np.mod(path_dir, 2 * np.pi) 
            temp_diff = np.abs(action_dir[:, np.newaxis] - path_dir)
            closest_indices = np.argmin(temp_diff, axis=0)
         #   print(tempx)
          #  print(tempy)
           # print(f'action_dir {action_dir }')
            #print(closest_indices)
           # print(temp_diff)
           # print(f'path_dir {path_dir}')
            #print(act_gids)
            path_act_gids[j] = np.array(act_gids.tolist())[closest_indices]
           # print(f'path_act_gids : {path_act_gids}')
        return path_act_gids
        
    ''' 
    def compute_l2_wmat(self):
        
        l2_gids = self.pop_dict['layer2']['ids']
        min_l2_gids = min(l2_gids)
        self.pop_dict["layer2"]['prop_dic']['positions'] 
        conns = nest.GetConnections(self.pop_dict['layer2']['ids'], self.pop_dict['layer2']['ids'])
        w_test=[]
        for c in conns:
            pre = c[0] - min_l2_gids
            post = c[1] - min_l2_gids
            if pre != post:
                pre_pos=self.pop_dict['layer2']['prop_dic']['positions'][pre]
                post_pos=self.pop_dict['layer2']['prop_dic']['positions'][post]
                w_max=500
                
                dist = (pre_pos[0]-post_pos[0])**2+(pre_pos[1]-post_pos[1])**2
                sigma = 1
                w = w_max*np.exp(-dist/sigma)
                nest.SetStatus([c], {'weight': w})
                w_test.append(w)
            else:
                w_test.append(0)
        #  (w_test)
    '''    
    def set_act_pop_wmat(self):

        act_gids = self.pop_dict['action']['ids']
        min_act_gids = int(min(act_gids.tolist()))

        conns = nest.GetConnections(self.pop_dict['action']['ids'], self.pop_dict['action']['ids'])
        connection_status = nest.GetStatus(conns)
        for i , c in enumerate(conns):
            pre = connection_status[i]["source"] - min_act_gids
            post = connection_status[i]["target"] - min_act_gids
            
            nest.SetStatus(c, {'weight': self.w_mat_action[post, pre]})


    def initialize_border(self):

        #border_centers [[0.0, 1.2], [1.2, 1.2], [1.2, 0.0], [1.2, -1.2], [0.0, -1.2], [-1.2, -1.2], [-1.2, 0.0], [-1.2, 1.2]]
    


        border_ids = self.pop_dict['border']['ids'].tolist()
        action_ids = self.pop_dict['action']['ids'].tolist()
        min_border_ids = np.min(border_ids)
        min_action_ids = np.min(action_ids)
        obs_ids = []
        try:
            obs_ids = self.pop_dict['obstacle']['ids']
        except KeyError:
            obs_ids = []

        # This gets the ids in sets of three, which correspond 
        # to the three border cells on each boundary of the 
        # environment (corner + wall + corner)
        if self.sim_env == 'openfield':
            border_id_blocks = [[border_ids[i - 1], border_ids[i], border_ids[i+1]] for i in range(0, 8, 2)]
        
        # Getting the border cells for tmaze environments is
        # much messier, and must be done explicitly
        elif self.sim_env == 'tmaze':
            blocks_dummy = [
                    [border_ids[0:2] + border_ids[13:]],
                    [border_ids[1:4] + border_ids[5:7]],
                    [border_ids[3:5] + border_ids[6:9] + border_ids[10:12]],
                    [border_ids[8:10] + border_ids[11:]]
                    ]

            # For some reason, the blocks are added as tuples and need to be 
            # unpacked before their contents can be used
            border_id_blocks = []
            for block in blocks_dummy:
                border_id_blocks.append(list(*block))

        print('border_id_blocks',border_id_blocks)
        phase = 0
        for selected_border_ids in border_id_blocks:
            # Get actions cells for current phase, then increment phase
            # for the next set of desired action cells
            selected_border_ids = selected_border_ids - min_border_ids
            selected_action_ids = self.border_finder(phase)

            selected_action_ids =selected_action_ids - min_action_ids
            print('selected_action_ids',selected_action_ids,'for the selected_border_ids ',selected_border_ids)
            #print('node_collection1',self.pop_dict['border']['ids'][selected_border_ids])
            #print('node_collection',[self.pop_dict['border']['ids'][i] for i in selected_border_ids] )
            #conn_tmp = nest.GetConnections([self.pop_dict['border']['ids'][i] for i in selected_border_ids],[self.pop_dict['action']['ids'][i] for i in selected_action_ids])

            border_node_ids = np.array(self.pop_dict['border']['ids'])  # Convert to NumPy array for flexibility
            action_node_ids = np.array(self.pop_dict['action']['ids'])

            # Use selected indices to get subsets
            selected_border_nodes = border_node_ids[selected_border_ids]
            selected_action_nodes = action_node_ids[selected_action_ids]
            # Sort the subsets to comply with NEST's requirements
            selected_border_nodes = np.sort(selected_border_nodes)
            selected_action_nodes = np.sort(selected_action_nodes)

            # Convert back to NodeCollection
            border_nodes = nest.NodeCollection(selected_border_nodes)
            action_nodes = nest.NodeCollection(selected_action_nodes)

            # Retrieve connections between selected nodes
            conn_tmp = nest.GetConnections(border_nodes, action_nodes)



            nest.SetStatus(conn_tmp, {'weight': -200.0})
            phase += np.pi / 2
            phase %= 2*np.pi
        
        
        # phase = np.pi
        phase = 1/2*np.pi
        for obs_id in obs_ids:
            selected_action_ids = self.border_finder(phase)
            action_nodes = nest.NodeCollection(selected_action_ids)
            conn_tmp = nest.GetConnections(obs_id, action_nodes)
            nest.SetStatus(conn_tmp, {'weight': -500.0})
            # phase += np.pi / 2
            # phase %= 2*np.pi # reset at boundary
        
    # gets the action cells associated with the given phase (direction)
    def border_finder(self, phase, trg='action'):
        if phase == 0:
            sel_dir = (np.abs(self.pop_dict[trg]['prop_dic']['action_phase'] - phase) <= np.pi / 2 + np.pi/12) | (
                    np.abs(self.pop_dict[trg]['prop_dic']['action_phase'] - phase) >= 3 * np.pi / 2 - np.pi/12)
            sel_trg_id = np.array(self.pop_dict[trg]['ids'])[sel_dir]
        else:
            sel_dir = np.abs(self.pop_dict[trg]['prop_dic']['action_phase'] - phase) <= np.pi / 2 + np.pi/12
            sel_trg_id = np.array(self.pop_dict[trg]['ids'])[sel_dir]
        return sel_trg_id.tolist()


    def internal_connections_map(self):
           
        

        REE = self.net_dict['layer2']['conn_dict_EE']['mask']['circular']['radius'] 
        REE *=self.net_dict['layer2']['conn_dict_EE']['radii_Coef'] 
        radii = np.linspace(0.1,REE ,5)


        AV_N_EE_at_r = np.zeros(len(radii))
        AV_W_EE_at_r = np.zeros(len(radii))
        AV_N_IE_at_r = np.zeros(len(radii))
        AV_W_IE_at_r = np.zeros(len(radii))
        AV_N_EI_at_r = np.zeros(len(radii))
        AV_W_EI_at_r = np.zeros(len(radii))
        AV_N_II_at_r = np.zeros(len(radii))
        AV_W_II_at_r = np.zeros(len(radii))
        mask_obj_at_center = nest.CreateMask(masktype="circular",specs = {"radius": 0.1} )
        source_center=nest.SelectNodesByMask(self.layer_l2,[0.0,0.0], mask_obj= mask_obj_at_center)
        source_center_inh=nest.SelectNodesByMask(self.layer_l2_inh,[0.0,0.0], mask_obj= mask_obj_at_center)

        # Loop over each radius to create spike recorders and multimeters dynamically
        for i, radius in enumerate(radii, start=1):
            # Calculate inner and outer radii
            inner_radius = radius
            outer_radius = inner_radius + 0.1

            # Format indices for filenames and object names (e.g., 01, 02, etc.)
            index_str = f"{i:02d}"

            # Spike recorder for excitatory neurons
            spike_file_exc = os.path.join(self.data_path, f"Exc{index_str}")
            p_dic_exc_spike = {'record_to': 'ascii', 'label': spike_file_exc}
            rec_exc = nest.Create('spike_recorder', params=p_dic_exc_spike,
                                positions=nest.spatial.grid(shape=[1, 1]))
            
            locals()[f"rec_exc_{index_str}"] = rec_exc  # Unique name for each spike recorder

            cdict_exc = {'rule': 'pairwise_bernoulli',
                        'p': 1.0,
                        'use_on_source': True,
                        'mask': {"doughnut": {"inner_radius": inner_radius, "outer_radius": outer_radius}}}

            nest.Connect(self.layer_l2, rec_exc, cdict_exc)

            
            mask_obj_at_r= nest.CreateMask(masktype="doughnut",specs = {"inner_radius": inner_radius, "outer_radius": outer_radius} )

            target_radi_r = nest.SelectNodesByMask(self.layer_l2,[0.0,0.0], mask_obj=mask_obj_at_r)
            target_radi_r_inh= nest.SelectNodesByMask(self.layer_l2_inh,[0.0,0.0], mask_obj=mask_obj_at_r)

            connections_center_to_r = nest.GetConnections(source_center , target_radi_r )
            conn_info = nest.GetStatus(connections_center_to_r)
            weights_ee_center_to_r= [nest.GetStatus(conn, 'weight')[0] for conn in connections_center_to_r]
            AV_W_EE_at_r[i-1] = sum(weights_ee_center_to_r) / len(weights_ee_center_to_r) if weights_ee_center_to_r else 0
            AV_N_EE_at_r[i-1] = len(weights_ee_center_to_r) / len(source_center)
            
            connections_center_to_r = nest.GetConnections(source_center , target_radi_r_inh )
            conn_info = nest.GetStatus(connections_center_to_r)
            weights_ie_center_to_r= [nest.GetStatus(conn, 'weight')[0] for conn in connections_center_to_r]
            AV_W_IE_at_r[i-1] = sum(weights_ie_center_to_r) / len(weights_ie_center_to_r) if weights_ie_center_to_r else 0
            AV_N_IE_at_r[i-1] = len(weights_ie_center_to_r) / len(source_center)
             
            connections_center_to_r = nest.GetConnections(source_center_inh , target_radi_r )
            conn_info = nest.GetStatus(connections_center_to_r)
            weights_ei_center_to_r= [nest.GetStatus(conn, 'weight')[0] for conn in connections_center_to_r]
            AV_W_EI_at_r[i-1] = sum(weights_ei_center_to_r) / len(weights_ei_center_to_r) if weights_ei_center_to_r else 0
            AV_N_EI_at_r[i-1] = len(weights_ei_center_to_r) / len(source_center_inh)

            connections_center_to_r = nest.GetConnections(source_center_inh , target_radi_r_inh )
            conn_info = nest.GetStatus(connections_center_to_r)
            weights_ii_center_to_r= [nest.GetStatus(conn, 'weight')[0] for conn in connections_center_to_r]
            AV_W_II_at_r[i-1] = sum(weights_ii_center_to_r) / len(weights_ii_center_to_r) if weights_ii_center_to_r else 0
            AV_N_II_at_r[i-1] = len(weights_ii_center_to_r) / len(source_center_inh)


            # Multimeter for excitatory neurons
            multimeter_file_exc = os.path.join(self.data_path, f"multimeter_Exc{index_str}")
            p_dic_exc_mm = {'record_to': 'ascii', 'label': multimeter_file_exc, 'record_from': ['V_m', 'g_ex', 'g_in']}
            mm_exc = nest.Create('multimeter', params=p_dic_exc_mm,
                                positions=nest.spatial.grid(shape=[1, 1]))
            
            locals()[f"mm_exc_{index_str}"] = mm_exc  # Unique name for each multimeter
            cdict_exc = {'rule': 'pairwise_bernoulli',
                        'p': 1.0,
                        'mask': {"doughnut": {"inner_radius": inner_radius, "outer_radius": outer_radius}}}
            nest.Connect(mm_exc, self.layer_l2, cdict_exc)

            # Spike recorder for inhibitory neurons
            spike_file_inh = os.path.join(self.data_path, f"Inh{index_str}")
            p_dic_inh_spike = {'record_to': 'ascii', 'label': spike_file_inh}
            rec_inh = nest.Create('spike_recorder', params=p_dic_inh_spike,
                                positions=nest.spatial.grid(shape=[1, 1]))
            
            locals()[f"rec_inh_{index_str}"] = rec_inh  # Unique name for each spike recorder

            cdict_inh = {'rule': 'pairwise_bernoulli',
                        'p': 1.0,
                        'use_on_source': True,
                        'mask': {"doughnut": {"inner_radius": inner_radius, "outer_radius": outer_radius}}}

            nest.Connect(self.layer_l2_inh, rec_inh, cdict_inh)

            # Multimeter for inhibitory neurons
            multimeter_file_inh = os.path.join(self.data_path, f"multimeter_Inh{index_str}")
            p_dic_inh_mm = {'record_to': 'ascii', 'label': multimeter_file_inh, 'record_from': ['V_m', 'g_ex', 'g_in']}
            mm_inh = nest.Create('multimeter', params=p_dic_inh_mm,
                                positions=nest.spatial.grid(shape=[1, 1]))
            
            locals()[f"mm_inh_{index_str}"] = mm_inh  # Unique name for each multimeter
            cdict_inh = {'rule': 'pairwise_bernoulli',
             'p': 1.0,
             'mask': {"doughnut": {"inner_radius": inner_radius, "outer_radius": outer_radius}}}
            nest.Connect(mm_inh, self.layer_l2_inh, cdict_inh)




        ######
        print("average_weights_EE_at_r" , AV_W_EE_at_r)
        print("average_number_EE_at_r" , AV_N_EE_at_r)
        print("average_weights_IE_at_r" , AV_W_IE_at_r)
        print("average_number_IE_at_r" , AV_N_IE_at_r)
        print("average_weights_EI_at_r" , AV_W_EI_at_r)
        print("average_number_EI_at_r" , AV_N_EI_at_r)
        print("average_weights_II_at_r" , AV_W_II_at_r)
        print("average_number_II_at_r" , AV_N_II_at_r)
        

        '''f
        # Define the synapse model you are interested in
        synapse_model = 'stdp_dopamine_synapse'

        # Get the default parameters of the synapse model
        parameters = nest.GetDefaults(synapse_model)

        # Print the parameters
        for param, value in parameters.items():
            print(f"{param}: {value}")

        print("##################")
           #define masks for a set of chains

        # Define the synapse model you are interested in
        neuron_model = 'aeif_cond_alpha'

        # Get the default parameters of the synapse model
        parameters = nest.GetDefaults(neuron_model)

        # Print the parameters
        for param, value in parameters.items():
            print(f"{param}: {value}")
   
        neuron_model = "aeif_cond_alpha_multisynapse"


        # Get the default parameters of the synapse model
        parameters = nest.GetDefaults(neuron_model)

        # Print the parameters
        for param, value in parameters.items():
            print(f"{param}: {value}")
        '''






    def connect_devices(self, pop):
        self.pop_dict[pop]['recorder'] = {}
        self.pop_dict[pop]['recorder_inh'] = {}
        sinks = self.net_dict[pop]['sinks']


        #print(nest.GetDefaults("spike_recorder"))
        for s_ in sinks.keys():
            if 'spike' in s_:
                if 'params' in sinks[s_]:
                    spike_file=None
                    p_dic = sinks[s_]['params']
                else:
                    spike_file = os.path.join(self.data_path, f"{pop}")
                    p_dic = { 'record_to': 'ascii','label': spike_file}
                    
                s_id = nest.Create(s_, params=p_dic)
                if spike_file:
                    nest.SetStatus( s_id, {  "file_extension" : "gdf"} )
                nest.Connect(self.pop_dict[pop]['ids'], s_id)

            elif 'voltmeter' in s_:  
                voltmeter_file = os.path.join(self.data_path, f"{pop}_voltmeter_data")
                voltmeter_file_center = os.path.join(self.data_path, f"{pop}_center_voltmeter_data")
                #print(nest.GetDefaults("voltmeter"))
                if 'params' in sinks[s_]:
                    p_dic = sinks[s_]['params']
                else:
                    p_dic = {'record_to': 'ascii','interval': 0.1, 'label': voltmeter_file}
                    p_dic_center = {'record_to': 'ascii','interval': 0.1, 'label': voltmeter_file_center}
                # Create the voltmeter
                
                #self.id_center_l2_inh 
                if pop == 'layer2':
                    v_id_l2 = nest.Create(s_, params=p_dic)
                    v_id_l2_center = nest.Create(s_, params=p_dic_center)
                    neuron_ids = self.pop_dict[pop]['ids'] 
                    sampled_neuron_ids = np.array(np.random.choice(neuron_ids.tolist(), size=50, replace=False)) - min(neuron_ids.tolist())  
                    sampled_neuron_ids = sorted(sampled_neuron_ids)
                    nest.Connect(v_id_l2,[neuron_ids.tolist()[i] for i in sampled_neuron_ids])
                    nest.Connect(v_id_l2_center,self.id_center_l2)
                if pop == 'layer2_inh':
                    v_id_l2_inh = nest.Create(s_, params=p_dic)
                    neuron_ids = self.pop_dict[pop]['ids'] 
                    sampled_neuron_ids = np.array(np.random.choice(neuron_ids.tolist(), size=50, replace=False)) - min(neuron_ids.tolist())  
                    sampled_neuron_ids = sorted(sampled_neuron_ids)
                    nest.Connect(v_id_l2_inh,[neuron_ids.tolist()[i] for i in sampled_neuron_ids])
                   # nest.Connect(v_id_l2_inh,[self.id_center_l2_inh])
                #nest.Connect([self.id_center_l2_inh], v_id)
            elif 'multimeter' in s_: 
                multimeter_file= os.path.join(self.data_path, f"{pop}_multimeter")
                p_dic = {'record_to': 'ascii', 'label': multimeter_file, 'record_from': ['V_m', 'I_syn_ex', 'I_syn_in']}
                mm = nest.Create('multimeter', params=p_dic)
                nest.SetStatus( mm, {  "file_extension" : "gdf"} )
                neuron_ids = self.pop_dict[pop]['ids']
                sampled_neuron_ids = np.array(np.linspace(min(neuron_ids.tolist()), max(neuron_ids.tolist()), num=10, dtype=int)) - min(neuron_ids.tolist())  
                sampled_neuron_ids = sorted(sampled_neuron_ids)
                nest.Connect(mm,[neuron_ids.tolist()[i] for i in sampled_neuron_ids])


            elif 'weight' in s_:
                if 'params' in sinks[s_]:
                    w_rec = nest.Create(s_, params=sinks[s_]['params'])
                else:
                    weight_file = os.path.join(self.data_path, f"{pop}")
                    p_dic = { 'record_to': 'ascii','label': weight_file}
                s_id = nest.Create(s_, params=p_dic)
                nest.SetStatus( s_id, {  "file_extension" : "csv"} )
                
                if pop != "action":
                    if pop == 'layer2':

                        # l2_to_l2
                        p_dic2 = {'record_to': 'ascii', 'label': os.path.join(self.data_path, "l2-l2")}
                        s_id2 = nest.Create(s_, params=p_dic2)  
                        nest.SetStatus( s_id2, {  "file_extension" : "csv"} )                      
                        syn_name = self.net_dict[pop]['conn_dict_EE']['synapse_model']+ "_" + pop
                        nest.CopyModel(self.net_dict[pop]['conn_dict_EE']['synapse_model'], syn_name,
                                   {'weight_recorder': s_id2[0]})
                        syn_name_chain = self.net_dict[pop]['chain_conn']['syn_spec']["synapse_model"]+"_chain"
                        nest.CopyModel(self.net_dict[pop]['chain_conn']['syn_spec']["synapse_model"], syn_name_chain,
                                   {'weight_recorder': s_id2[0]})
                        self.net_dict[pop]['chain_conn']['syn_spec']["synapse_model"] = syn_name_chain
                        self.net_dict[pop]['conn_dict_EE']['synapse_model'] = syn_name
                       # print(syn_name)
                        self.pop_dict[pop]['recorder'] = s_id2



                        # l2_to_l2INH

                        p_dic3 = {'record_to': 'ascii', 'label': os.path.join(self.data_path, "l2-l2inh")}
                        s_id3 = nest.Create(s_, params=p_dic3)  
                        nest.SetStatus( s_id3, {  "file_extension" : "csv"} )                      
                        syn_name = self.net_dict[pop]['conn_dict_IE']['synapse_model']+ "_" + pop
                        nest.CopyModel(self.net_dict[pop]['conn_dict_IE']['synapse_model'], syn_name,
                                   {'weight_recorder': s_id3[0]})
                        self.net_dict[pop]['conn_dict_IE']['synapse_model'] = syn_name
                       # print(syn_name)
                        self.pop_dict[pop]['recorder_inh'] = s_id3





                    if pop != 'place':
                        syn_name = self.net_dict[pop]['trg_conn']['syn_spec']['synapse_model']+ "pop" + pop
                        nest.CopyModel(self.net_dict[pop]['trg_conn']['syn_spec']['synapse_model'], syn_name,
                                   {'weight_recorder': s_id[0]})
                       # print(syn_name)           
                        self.net_dict[pop]['trg_conn']['syn_spec']['synapse_model'] = syn_name
                    if pop=='place':
                        p_dic3 = { 'record_to': 'ascii','label': os.path.join(self.data_path, "place-l2")}
                        s_id3 = nest.Create(s_, params=p_dic3)
                        nest.SetStatus( s_id3, {  "file_extension" : "csv"} )
                        syn_name = self.net_dict[pop]['trg_conn']['syn_spec']['synapse_model'] + "_" + pop
                        nest.CopyModel(self.net_dict[pop]['trg_conn']['syn_spec']['synapse_model'], syn_name,
                                   {'weight_recorder': s_id3[0]})
                        self.net_dict[pop]['trg_conn']['syn_spec']['synapse_model'] = syn_name
                        
                        self.pop_dict[pop]['recorder'] = s_id3
            
            self.pop_dict[pop]['recorder'] = s_id

    def save_initial_weights(self):

        f_id = open(os.path.join(self.data_path, 'initial_weights.dat'), 'w')
        f_id.write('pre\tpost\tweight\n')
        conns = nest.GetConnections()
        for conn in conns:
        # Get connection details directly
            source = conn.get("source")
            target = conn.get("target")
            weight = conn.get("weight")
            f_id.write(f'{source}\t{target}\t{weight}\n')
        f_id.close()    
    
    def get_weights(self, pre_pop , post_pop):

        conns = nest.GetConnections(self.pop_dict[pre_pop]['ids'],self.pop_dict[post_pop]['ids'])
     
        return conns

    def save_weights_after_reaching_goal(self,number_succesful_trials,seed):

        f_id = open(os.path.join(self.weight_path, 
                            f'trained_weights_{seed}_{self.sim_dict["sim_start_time"]}_{number_succesful_trials}.dat'), 'w')
        
        conns = nest.GetConnections()
        for conn in conns:
        # Get connection details directly
            source = conn.get("source")
            target = conn.get("target")
            weight = conn.get("weight")
            f_id.write(f'{source}\t{target}\t{weight}\n')
        f_id.close()  


    def setting_initial_weights(self, number_succesful_trials,seed):  
        file_path = os.path.join(self.weight_path, f'trained_weights_{seed}_{number_succesful_trials}.dat')  

        if not os.path.exists(file_path):  
            print(f"Weight file {file_path} not found. Using default weights.")  
            return  

        with open(file_path, 'r') as f_id:  
            next(f_id)  # Skip the first line (column headers)

            for line in f_id:  
                source, target, weight = map(float, line.strip().split('\t'))  
                # Convert to NodeCollections
                source_nodes = nest.NodeCollection([int(source)])
                target_nodes = nest.NodeCollection([int(target)])

                # Retrieve the connection
                conn = nest.GetConnections(source_nodes, target_nodes)  

                if conn:  # Ensure connection exists before setting weights
                    conn.set(weight = weight)  



    def synaptic_scaling(self, neurons_to_be_scaled, outgoing_synapses):
        w_tot = []

        for group in outgoing_synapses:  # Fixed variable name
            if group == "action":
                weight = self.net_dict["layer2"]["weight_to_action"]
                num_neurons = self.net_dict['action']["num_neurons"]

                W = float(weight)
                
            elif group == "layer2":
                #W = self.net_dict['layer2']['conn_dict_EE']['weights']['mean'] * self.NEE * self.net_dict['layer2']['conn_dict_EE']['weight_Coef']
                W = self.net_dict['layer2']['conn_dict_EE']['weights']['mean'] * self.net_dict['layer2']['conn_dict_EE']['weight_Coef']
            elif group == "layer2_inh":
                #W = self.net_dict['layer2']['conn_dict_IE']['weights']['mean'] * self.NIE * self.net_dict['layer2']['conn_dict_EE']['weight_Coef']
                W = self.net_dict['layer2']['conn_dict_IE']['weights']['mean'] *  self.net_dict['layer2']['conn_dict_EE']['weight_Coef']
            else:
                raise ValueError(f"Unknown synapse group: {group}")  # Handle unexpected groups
            w_tot.append(W)

        for i, out_pop in enumerate(outgoing_synapses):  # Use enumerate()
            target_nodes = self.pop_dict[out_pop]['ids']
            av_synapse_weight_before = 0.0
            av_synapse_weight_after = 0.0
            n_nodes = len(neurons_to_be_scaled)

            print(f"####### Scaling connections to {len(target_nodes)} target nodes: {out_pop}")
            for source in neurons_to_be_scaled:
                source_node = nest.NodeCollection([int(source)])

                # Get all outgoing connections from the source neuron
                conn = nest.GetConnections(source_node, target_nodes)


                w_before = np.array(conn.get("weight"))

                w_updated = w_before.copy()

                non_zero_indices = np.where(w_before > 0)[0]

                if len(non_zero_indices) == 0:  # Skip if all weights are zero
                    continue  
                av_synapse_weight_before += np.mean(w_before) / n_nodes
                w_nonzero = w_before[non_zero_indices]

                n = len(w_nonzero)  

                w_new = w_nonzero * (w_tot[i]  * n / np.sum(w_nonzero))

                w_updated[non_zero_indices] = w_new

                av_synapse_weight_after += np.mean(w_updated) / n_nodes

                conn.set(weight=w_updated.tolist())
            print(f"average of synapses to the nodes which fired was {av_synapse_weight_before} before scaling")
            print(f"average of synapses to the nodes which fired become {av_synapse_weight_after} after scaling")
    '''
    f_id = open(os.path.join(self.data_path, f'temp_weights_{pre_pop}_{post_pop}.dat'), 'w')
    f_id.write('time\tpre\tpost\tweight\n')
    for row in conns:
        stat_tmp = nest.GetStatus(row)[0]
        f_id.write('{}\t{}\t{}\t{}\n'.format(current_time,stat_tmp['source'], stat_tmp['target'], stat_tmp['weight']))
    f_id.close()
    '''
    def normalize_weights( self,scale=1):
        scale = self.net_dict['layer2']['trg_conn']['normalization_scale']
        w_target = scale * self.net_dict['layer2']['trg_conn']['syn_spec']['weight']
        #should one normalize the delta_w ? 
        action_neurons = self.pop_dict['action']['ids'] 
        for neuron in action_neurons:
            conn = nest.GetConnections(target=neuron)
            w = np.array(conn.get("weight"))
            w_normed = w / sum(abs(w))  # L1-norm
            conn.set(weight = w_target * w_normed) 





    def del_zero_pops(self):
        del_list = []
        for pop in self.net_dict.keys():
            if self.net_dict[pop]['num_neurons'] == 0:
                del_list.append(self.net_dict[pop])
                self.net_dict.pop(pop) #Note that the pop METHOD is being called here

    def create_network(self):
        self._istest_(False)
        self._remove_existing_gdffiles_()
        self.pop_dict = {}
        for pop in self.net_dict.keys():
            # Creating populations of neurons
            if self.net_dict[pop]['num_neurons'] > 0:
                print('%%%%%%% Creating '+pop+'%%%%%')
                self.pop_dict[pop] = {}
                self.create_pop(pop)

            if pop == 'action':
                # Assigning actions vectors to action neurons
                self.assign_action()

        #self.del_zero_pops()
            
        for pop in self.net_dict.keys():
            self.connect_devices(pop)
            # Connecting populations to populations
            print("Connecting "+pop)
            self.connect_populations(pop)
            print("Creat_connect_input_to "+pop)
            self.create_connect_input(pop)
            if pop == 'action':
                self.compute_act_pop_wmat(scale=7)
                self.set_act_pop_wmat()
                print(" set the ring internal connections")
            if pop == 'layer2':
                if self.net_dict['place']['forced_path'] == 'Mixed' or self.net_dict['place']['forced_path'] == 'Forced':
                    self.Neuron_chain()
                #self.rest_chain_reactor()
            if pop == 'obstacle':
                print("Preparing Obstacle firing fields.......")
                self.assign_obs_firing_field()

       # self.Auxillary_input_to_action()
        self.internal_connections_map()
        if self.net_dict['place']['forced_path'] != 'Forced':
            self.assign_border_firing_field()
            self.initialize_border()
        

    def setup(self):

        self.setup_nest()
        self.load_trial_data()
        self.create_network()
        print( "#### network is created ######" )
        self.save_initial_weights()
        #print( "#### Initial Weights are saved  ######" )
        self.plot_layers()
        #print( "#### Grid plots   ######" )
        
    def save_weights(self, trial):
        
        if trial == -1:
            trial = self.sim_dict["max_num_trs"]+1
        f_id = open(os.path.join(self.data_path, f'weights-tr{trial}.dat'), 'w')
        f_id.write('pre\tpost\tweight\n')
        conns = nest.GetConnections()
        for row in conns:
            stat_tmp = nest.GetStatus([row])[0]
            f_id.write('{}\t{}\t{}\n'.format(stat_tmp['source'], stat_tmp['target'], stat_tmp['weight']))
        f_id.close()
        print(f"Saved connectivity data from trial {trial}")

    def save_chain_ids_into_file (self):  
        
        f_id = open(os.path.join(self.data_path, f'chain_ids.dat'), 'w')
        f_id.write('chain_number\tSeq_Num_pre\tSeq_Num_post\tpre\tpost\tweight\n')
        for syn in self.chain_info:
            f_id.write('{}\t{}\t{}\t{}\t{}\t{}\n'.format(syn[0], syn[1], syn[2],syn[3],syn[4],syn[5]))
        f_id.close()
        print(f"Saved chain data")




