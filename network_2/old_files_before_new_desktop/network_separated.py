#!/usr/bin/env python3

import nest
import nest.topology as topp
import numpy as np
import os
import pandas as pd
from copy import deepcopy
import json
import pprint as pr
import matplotlib.pyplot as plt
from matplotlib.pyplot import cm
import math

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
        self.sim_env = env_dict['sim_env']
        self.rem_zero_pop()
        self._create_dir_('data_path')
        # *:Iterating over all contents of the following expression (here is list).
        fig_path = os.path.join(*sim_dict['data_path'].split('/')[:-1], 'fig')
        self.sim_dict['fig_path'] = fig_path
        self._create_dir_('fig_path')
        self.sim_interval = [0]
        self.curr_pos = np.array([0., 0.])
        self.rat_pos = [self.curr_pos]
        self.rat_pos_all = [self.curr_pos]
        self.epsilon = 1e-4
        self._last_music_ch_id = 0
        self.data_path = self.sim_dict['data_path']
        self.fig_path = self.sim_dict['fig_path']
        
        self.f_tr_loc = open(os.path.join(self.data_path, 'locs_time.dat'), 'w')
        self.f_tr_loc.write('trial\ttime\tx\ty\n')
        
        
        

    def _istest_(self, flag=False):

        if flag:
            self.data_path = self.sim_dict['data_path'] + '_test'
            self.fig_path = self.sim_dict['fig_path'] + '_test'
        else:
            self.data_path = self.sim_dict['data_path']
            self.fig_path = self.sim_dict['fig_path']

    def _create_dir_(self, name):

        for l in ['', '_test']:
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
        kernel_dict = {'resolution': self.sim_resolution, 'grng_seed': grng_seed, 'rng_seeds': rng_seeds,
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
            par_def = nest.GetStatus([pop_ids[0]], par_rnd_dic['par'])[0]
            dev_from_def = par_rnd_dic['dev_from_def']

            par_rnd = self.pyrngs[0].uniform(par_def - dev_from_def, par_def + dev_from_def, size=len(pop_ids))
            nest.SetStatus(pop_ids, par_rnd_dic['par'], par_rnd)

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

        self.cell_center_list('grid_pos.json', pop)
                
        layer_dict = {"positions": self.cell_centers,
                      "extent" : [2.4 + self.epsilon / 2, 2.4 + self.epsilon / 2],
#                      "center" : [0.0,0.0],
                      "elements" : self.net_dict[pop]['model']}
                    
        layer = topp.CreateLayer(layer_dict)
        if pop=='place':
            self.layer_pl=layer
        if pop == 'layer2':
            self.layer_l2=layer
        if pop == 'layer2_inh':
            self.layer_l2_inh=layer   
             
        pop_ids = nest.GetNodes(layer)[0]

        locations = np.array(topp.GetPosition(pop_ids))
        topp_info = dict(layer_id=layer, positions=locations)

        self.xmin = locations[:, 0].min()
        self.xmax = locations[:, 0].max()

        self.ymin = locations[:, 1].min()
        self.ymax = locations[:, 1].max()

        self._write_id_pos_file(pop_ids, locations, pop)
        
        return topp_info, pop_ids

    def path_generator(self, num_points , Spot_Stop= False):
        
 
        x_init= self.sim_dict['trial_params']['start_x'][0]
        y_init= self.sim_dict['trial_params']['start_y'][0]
        
        x_goal=self.sim_dict['trial_params']['goal_x'][0]
        y_goal=self.sim_dict['trial_params']['goal_y'][0]
        
        p0 = np.array([x_init, y_init])
        p2 = np.array([x_goal, y_goal])
    
    # Choose a control point p1 that lies within the bounds and creates a curve
        #p1 = np.array([(x_init + x_goal) / 2, self.ymax if y_init < y_goal else self.ymin])
        p1 = np.array([x_init , self.ymax if y_init < y_goal else self.ymin])

    # Generate the curve using the parametric form of a quadratic Bézier curve
        t = np.linspace(0, 1, num_points)
        
        if not Spot_Stop:
            curve = (1 - t)**2 * p0[:, np.newaxis] + 2 * (1 - t) * t * p1[:, np.newaxis] + t**2 * p2[:, np.newaxis]

        if Spot_Stop:
            percent_Stop = 0.05
            percent_outside = 0.25
            t_stop = self.sim_dict['explore']["max_tr_dur"] * percent_Stop
            num_stop = percent_Stop * num_points
            num_out = percent_outside * num_points
            curve_x = []
            curve_y = []
            x_outside = 60.0
            y_outside = 60.0  
            t_temp = 0

            while t_temp <= num_points: 
                if t_temp + num_stop < num_points:
                    curve_x.extend([x_init] * int(num_stop))  
                    curve_y.extend([y_init] * int(num_stop))
                    t_temp += num_stop
                else:
                    curve_x.extend([x_outside] * int(num_points - t_temp))
                    curve_y.extend([y_outside] * int(num_points - t_temp))
                    break  

                if t_temp + num_out < num_points:
                    curve_x.extend([x_outside] * int(num_out))
                    curve_y.extend([y_outside] * int(num_out))
                    t_temp += num_out
                else:
                    curve_x.extend([x_outside] * int(num_points - t_temp))
                    curve_y.extend([y_outside] * int(num_points - t_temp))
                    break  

            curve_x = np.array(curve_x)  
            curve_y = np.array(curve_y)
            curve = np.vstack((curve_x, curve_y))
            #print('curve',curve)
        return curve
        
    def Path_input_place_cells(self):
        #path_x = self.x_strings[0]
        #path_y = self.y_strings[0]
        num_points = np.int(10)
        v = 0.1
        curve = self.path_generator(num_points,Spot_Stop= False) 
        path_x = curve[0]
        path_y = curve[1]
        distances = np.sqrt(np.diff(path_x)**2 + np.diff(path_y)**2 )
        total_distance = np.sum(distances)/len(path_x)
        # Calculate the average time between any two points
        average_time = total_distance / v
        columns_gap = np.sqrt(self.net_dict['place']['num_neurons'])
        num_neurons_place = self.net_dict['place']['num_neurons']
        Inhom_poisson_generator_place=nest.Create("inhomogeneous_poisson_generator",n=num_neurons_place)
       
        pop_ids = nest.GetNodes(self.layer_pl)[0]     	
        place_ids = topp.GetPosition(pop_ids)
        min_pl_ids = min(place_ids)
        rates_place_cells = self.Calc_Place_rates(path_x , path_y)
        T_explore_samples= [] 
        T_total_samples = []
        trial_num = []
        temp= 1
        for i in range(int(self.sim_dict['explore']["num_of_explore_phases"])):
            t_init = i * self.sim_dict['explore']["trials_per_explore"]*self.sim_dict['explore']["max_tr_dur"] + i * self.sim_dict['rest']["trials_per_rest"]*self.sim_dict['rest']["max_tr_dur"]
            t_final = t_init + self.sim_dict['explore']["trials_per_explore"]*self.sim_dict['explore']["max_tr_dur"] 
            
            t_final_rest=t_final + self.sim_dict['rest']["trials_per_rest"]*self.sim_dict['rest']["max_tr_dur"] 
            
            #t_samples = np.linspace( t_init, t_final ,5, dtype=float).round()
            t_samples = np.linspace( t_init+ 1, t_final, num_points, dtype=float)    	
            t_samples_rounded = np.round(t_samples)


            
            T_explore_samples = np.concatenate((T_explore_samples, t_samples_rounded))

         
            T_total_samples = np.concatenate((T_total_samples, t_samples_rounded))

                        
            t_samples_rest = np.linspace( t_final+ 1, t_final_rest, num_points, dtype=float)
            t_samples_rest_rounded = np.round(t_samples_rest)
                        
            T_total_samples = np.concatenate((T_total_samples, t_samples_rest_rounded))

            '''
            T_total_samples.append(np.round(t_samples_rest))
            trial_num.append(temp*np.ones_like(t_samples))
            trial_num.append((temp+1)*np.ones_like(t_samples_rest))
            

            # Concatenate trial numbers
            trial_num = np.concatenate((trial_num, temp * np.ones_like(t_samples))) if trial_num else temp * np.ones_like(t_samples)
            trial_num = np.concatenate((trial_num, (temp + 1) * np.ones_like(t_samples_rest)))
            '''




            pos_x_rest = self.sim_dict["trial_params"]["start_x"][1]
            pos_y_rest = self.sim_dict["trial_params"]["start_y"][1]
            
            for i , t in enumerate(t_samples):
                self.f_tr_loc.write('{:d}\t{:.5f}\t{:.5f}\t{:.5f}\n'.format(temp, t, path_x[i], path_y[i]))
            for i ,t in enumerate(t_samples_rest):
                self.f_tr_loc.write('{:d}\t{:.5f}\t{:.5f}\t{:.5f}\n'.format(temp+1, t, pos_x_rest, pos_y_rest))
            temp +=1
            
       # print("T_explore_time_points:",T_explore_samples)
        
        for i in range(num_neurons_place): 
            rates_place_cells[i][-1] = 0 
           # print(rates_place_cells[i])
            #print(self.sim_dict['explore']["num_of_explore_phases"])
            rate_array = np.tile(rates_place_cells[i] , int(self.sim_dict['explore']["num_of_explore_phases"]))
            #print(rate_array)
            nest.SetStatus([Inhom_poisson_generator_place[i]], {'rate_times': T_explore_samples, 'rate_values': rate_array })
            
            nest.Connect([Inhom_poisson_generator_place[i]], [pop_ids[i]])
         
        id_center_place = topp.FindNearestElement(self.layer_pl,locations=[0.0, 0.0])[0]    

        
    def Calc_Place_rates(self , x , y):
        pop_ids = nest.GetNodes(self.layer_pl)[0]
        num_neurons_place = self.net_dict['place']['num_neurons']
        num_points = len(x)
        rates_place_cells = np.zeros((num_neurons_place, num_points))
        place_ids = topp.GetPosition(pop_ids)
 
        place_locations = np.array(topp.GetPosition(pop_ids))
        min_pl_ids = min(place_ids)
        sigma = self.net_dict['place']["cells_prop"]["p_row_sigma"] 
        max_fr = self.net_dict['place']["cells_prop"]["max_fr"]
        
        for i , n_id in enumerate(place_ids):
            place_x = place_locations[i][0]
            place_y = place_locations[i][1]
            #print(f"place_x: {place_x}")  

            distance_squared = ((x - place_x)**2 / sigma**2 + (y - place_y)**2 / sigma**2)
            temp_rate = max_fr * np.exp(-0.5 * distance_squared)
            
            #distance = np.sqrt((x - place_x)**2 + (y - place_y)**2)
            #temp_rate = max_fr * np.exp( - distance / sigma)
            rates_place_cells[i] = temp_rate
        print(rates_place_cells)
        return rates_place_cells
        

   # def ids_layer2_along_the_path(self):
        ### at each point along the path take the nearest neighbour id of layer 2 ####

    
        
        

    def Neuron_chain(self):
        #define masks for a set of chains

        # Define the synapse model you are interested in
        #synapse_model = 'stdp_synapse'

        # Get the default parameters of the synapse model
        #parameters = nest.GetDefaults(synapse_model)

        # Print the parameters
       # for param, value in parameters.items():
        #ä    print(f"{param}: {value}")


        self.length_of_the_string =3
        N_neurons_in_mask = 5
        self.number_of_neuron_chains = 1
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
                curve = self.path_generator(self.length_of_the_string) 
                x_chain[j] = curve[0]
                y_chain[j] = curve[1]
        
       # print(f' xchain is :{x_chain}')
     #   self.x_strings= np.append(np.array([0]),x_chain)
      #  self.y_strings= np.append(np.array([0]),y_chain)
      
      
        #self.x_strings= np.append(np.zeros((self.number_of_neuron_chains ,1 )),x_chain ,axis=1)
        #self.y_strings= np.append(np.zeros((self.number_of_neuron_chains ,1) ),y_chain,axis=1)
        self.x_strings= x_chain 
        self.y_strings= y_chain
        columns_gap = np.sqrt(N_neuorns_layer2)
       # print(f' x_strings is :{self.x_strings}')
        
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

            
        min_id_layer2= np.min(nest.GetNodes(self.layer_l2)[0])   
        max_id_layer2= np.max(nest.GetNodes(self.layer_l2)[0])    
        
        
        
        
        for j in range(self.number_of_neuron_chains):        
            mask = np.zeros((self.length_of_the_string, N_neurons_in_mask), dtype=np.int32)
            for i in range(self.length_of_the_string):
                id_center = topp.FindNearestElement(self.layer_l2,locations=[self.x_strings[j][i], self.y_strings[j][i]])[0]
               # mask[i] = [ id_center , id_center+1, id_center-1 , id_center+columns_gap , id_center+columns_gap+1 , id_center+columns_gap-1,id_center-columns_gap, id_center-columns_gap+1, id_center-columns_gap-1]
                #mask[i] = [ id_center]
                mask[i] = [ id_center , id_center+1, id_center-1 , id_center+columns_gap, id_center+columns_gap+1]
                mask[i] = [min(max_id_layer2, max(min_id_layer2, x)) for x in mask[i]]
               # print(f'chain in layer2 ids: {mask[i]}')
                self.chain_centers.append(id_center)
            for i in range(self.length_of_the_string-1):
            #nest.Connect(mask[i].tolist() ,mask[i+1].tolist() , conn_dict_Recurrent, syn_spec= syn_dict_Recurrent)
                connections = nest.GetConnections(mask[i].tolist(),mask[i+1].tolist())
                print(connections)

                '''
                for conn in connections:
                    conn_info = nest.GetStatus([conn])
                    pre_neuron = conn_info[0]['source']  # Presynaptic neuron ID
                    post_neuron = conn_info[0]['target']         

                    nest.SetStatus(connections , {"weight": w_mat[j][i]})
                    nest.SetStatus(connections , {"delay": 50.0})
                    conn_info = nest.GetStatus([conn])
                    
                    weight = conn_info[0]['weight']
                    delay = conn_info[0]['delay']
                    print('delay is ',delay)
                ''' 
                      
                #### CONNECTING NEURONS in THE CHAIN sequentially ####    
                #nest.Connect(mask[i].tolist() ,mask[i+1].tolist() , **self.net_dict['layer2']['chain_conn'])
                
                for pre_neuron in mask[i]:
                    for post_neuron in mask[i + 1]:
                        # Check if there's no existing connection between the pair of neurons
                        if not nest.GetConnections([pre_neuron], [post_neuron]):
                            # Establish a new connection if there's no existing connection
                            nest.Connect([pre_neuron], [post_neuron], **self.net_dict['layer2']['chain_conn'])
     


                conn = nest.GetConnections(mask[i].tolist(),mask[i+1].tolist())
                nest.SetStatus(conn, {"weight": w_mat[j][i]})
                nest.SetStatus(conn , {"delay": 25.0})
                conn_info = nest.GetStatus(conn)
                    
                weight = conn_info[0]['weight']
                delay = conn_info[0]['delay']
                print('delay2 is ',delay)

                for id_pre in  mask[i]:
                    for id_post in mask[i+1]:
                        temp= [j,i,i+1,id_pre,id_post,w_mat[j][i]]
                        self.chain_info.append(temp)

                ####### CONNECTING NEURONS in assemblies to the next one #####
                
                if i <= self.length_of_the_string-3 : 
                    for pre_neuron in mask[i]:
                        for post_neuron in mask[i + 2]:
                            # Check if there's no existing connection between the pair of neurons
                            if not nest.GetConnections([pre_neuron], [post_neuron]):
                                # Establish a new connection if there's no existing connection
                                nest.Connect([pre_neuron], [post_neuron], **self.net_dict['layer2']['chain_conn'])
                    
                    conn = nest.GetConnections(mask[i].tolist(),mask[i+2].tolist())
                    nest.SetStatus(conn, {"weight": w_mat[j][i]})
                    nest.SetStatus(conn, {"delay": 8.0})
                    for id_pre in  mask[i]:
                        for id_post in mask[i+2]:
                            temp= [j,i,i+2,id_pre,id_post,w_mat[j][i]]
                            self.chain_info.append(temp)
                


            ids_action_along_path = self.IDs_action_along_chain()
            Weight_Rec_Act = 85.0 
            Num_post_Neurons_each_side = 1
            num_ids=40


            for i in range(self.length_of_the_string-1):    
                #### CONNECTING NEURONS OF THE CHAIN TO THE  ACTION ####
                
                selected_id = np.int(ids_action_along_path[j][i])
                left_adjacent = [(selected_id - i) % num_ids for i in range(1, 1+Num_post_Neurons_each_side)]
                right_adjacent = [(selected_id + i) % num_ids for i in range(1, 1+Num_post_Neurons_each_side)]
                adjacent_ids = left_adjacent[::-1] + [selected_id] + right_adjacent
                adjacent_ids_np = [np.int32(id) for id in adjacent_ids]

                conn_temp = nest.GetConnections(mask[i].tolist(), adjacent_ids_np  )
           

                nest.SetStatus(conn_temp, {"weight": Weight_Rec_Act})
             #   print(f'connection chain to action cells : {conn_temp}')

        
        
    	###### apply higher noise to the start of the chain ######
        '''
        id_center = topp.FindNearestElement(self.layer_l2,[self.x_strings[0][0], self.y_strings[0][0]])[0]
       
      #  mask_around_center = [ id_center , id_center+1, id_center-1 , id_center+columns_gap , id_center+columns_gap+1 , id_center+columns_gap-1,id_center-columns_gap, id_center-columns_gap+1, id_center-columns_gap-1]
        mask_around_center = [ id_center , id_center+1, id_center-1 , id_center+columns_gap, id_center+columns_gap+1]
       
        mask_around_center = [int(x) for x in mask_around_center]
        T_rest_samples = []
        
        rate_center = self.net_dict['layer2']['ext_inputs']['model_params']['rate_rest'] * 30.0
        
        
        for i in range(int(self.sim_dict['explore']["num_of_explore_phases"])):
            t_init = (i+1) * self.sim_dict['explore']["trials_per_explore"]*self.sim_dict['explore']["max_tr_dur"] + i * self.sim_dict['rest']["trials_per_rest"]*self.sim_dict['rest']["max_tr_dur"]
            t_final = t_init + self.sim_dict['rest']["trials_per_rest"]*self.sim_dict['rest']["max_tr_dur"]
            
            #t_samples = np.linspace( t_init, t_final ,5, dtype=float).round()
            t_samples = np.arange( t_init, t_final-300.0 ,300.0, dtype=float)
            
            T_rest_samples.append(t_samples[0])
            for i in range(1, len(t_samples)):
                T_rest_samples.append(T_rest_samples[-1] + 20.0)
                T_rest_samples.append(t_samples[i])
            T_rest_samples.append(T_rest_samples[-1] + 20.0)
            

        rate_vector = [float(rate_center) if i % 2 == 0 else float(0.0) for i in range(int(len(T_rest_samples)))]
        
        Inhom_poisson_generator_center=nest.Create("inhomogeneous_poisson_generator",n=1)
        nest.SetStatus(Inhom_poisson_generator_center, {'rate_times': T_rest_samples, 'rate_values': rate_vector})    

        nest.Connect(Inhom_poisson_generator_center, mask_around_center, "all_to_all", syn_spec={"weight":1.0})

        '''
        self.save_chain_ids_into_file()

    def plot_layers(self):
        fig_p = f'{self.fig_path}-{str(self.sim_dict["master_rng_seed"])}'
        ctr_pl = topp.FindCenterElement(self.layer_pl)
        ctr_l2=topp.FindCenterElement(self.layer_l2)
        ctr_l2_inh = topp.FindCenterElement(self.layer_l2_inh)
        
        fig1=topp.PlotLayer(self.layer_pl)
        topp.PlotTargets(ctr_pl,self.layer_l2,fig=fig1,
                src_size=250, tgt_color='red', tgt_size=20, mask_color='red')
        plt.savefig(fig_p+"/Place_to_l2.png")
        
        fig2=topp.PlotLayer(self.layer_l2)
        topp.PlotTargets(ctr_l2,self.layer_l2,fig=fig2,
                src_size=250, tgt_color='red', tgt_size=20, mask_color='red')
        #first chain connection
        color = cm.rainbow(np.linspace(0, 1, self.number_of_neuron_chains))
        for j in range ( self.number_of_neuron_chains):
            for i in range(self.length_of_the_string):        
                id_center_temp = topp.FindNearestElement(self.layer_l2,locations=[self.x_strings[j][i], self.y_strings[j][i]])       
                topp.PlotTargets(id_center_temp,self.layer_l2,fig=fig2, src_size=250, tgt_color=color[j] , tgt_size=20, mask_color='blue')
                
        # topp.DumpLayerConnections(self.layer_pl,self.layer_l2,'weightMatrix.txt')
        #topp.PlotKernel(self.layer_pl,ctr_l2,fig=fig2,tgt_color='red', tgt_size=50, 
        #                src_color='blue', src_size=20, mask_color='yellow')
        plt.savefig(fig_p+"/l2_l2.png")
        
        fig3 = topp.PlotLayer(self.layer_l2_inh)
        topp.PlotTargets(ctr_l2_inh,self.layer_l2,fig=fig3,
                src_size=250, tgt_color='red', tgt_size=20, mask_color='red')
        topp.PlotTargets(ctr_l2_inh,self.layer_l2_inh,fig=fig3,
                src_size=250, tgt_color='black', tgt_size=20, mask_color='black')
        plt.savefig(fig_p+"/l2inh_l2.png")
        
        
        fig4 = topp.PlotLayer(self.layer_l2)
        topp.PlotTargets(ctr_l2,self.layer_l2,fig=fig4,
                src_size=250, tgt_color='red', tgt_size=20, mask_color='red')
        topp.PlotTargets(ctr_l2,self.layer_l2_inh,fig=fig4,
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
                orig_synmodel = deepcopy(self.net_dict[pre_pop]['trg_conn']['syn_spec']['model'])
        
            if 'dopamine' in orig_synmodel:
                vol_trans = nest.Create('volume_transmitter', 1)
                nest.Connect(self.pop_dict[pop]['ids'], vol_trans)
                new_synmode = orig_synmodel + '_with_vt_{}'.format(pop)
                nest.CopyModel(orig_synmodel, new_synmode, {'vt': vol_trans[0]})
                nest.SetDefaults(new_synmode, self.net_dict[pre_pop]['syn_params_to_action_DOP'])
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


            if 'dopamine' in self.net_dict[pre_pop]['conn_dict_IE']['synapse_model']:
                orig_synmodel = deepcopy(self.net_dict[pre_pop]['conn_dict_IE']['synapse_model'])
            if 'dopamine' in orig_synmodel:
                vol_trans4 = nest.Create('volume_transmitter', 1)
                nest.Connect(self.pop_dict[pop]['ids'], vol_trans4)
                new_synmode = orig_synmodel + '_with_vt_E_to_I{}'.format(pop)
                nest.CopyModel(orig_synmodel, new_synmode, {'vt': vol_trans4[0]})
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
            self.net_dict[pop]['trg_conn']['syn_spec']['weight'] = {'distribution': par_rnd_dic['dist'], 'mu': float(
                self.net_dict[pop]['trg_conn']['syn_spec']['weight']), 'sigma': par_rnd_dic['std']}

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
            nest.Connect(self.pop_dict[pop]['ids'], self.pop_dict[trg]['ids'], **self.net_dict[pop]['trg_conn'])
            
                    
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
                        'synapse_model':self.net_dict[pop]['trg_conn']['syn_spec']['model'],
                        'weights': {'gaussian': {'p_center': self.net_dict[pop]['trg_conn']['syn_spec']['max_weight'], 'sigma': 0.15}}
	    				} 
# 	        nest.CopyModel(self.net_dict[pop]['trg_conn2']['syn_spec']['model'],'pl_l2_spatial', self.net_dict[pop]['syn_params2'])
            topp.ConnectLayers(self.layer_pl,self.layer_l2,conndict)


        # CONNECT LAYER2 TO LAYER2 AND TO LAYER2_INH
        if pop=="layer2": 
            

            balanced_condition = False
            WEE = self.net_dict[pop]['conn_dict_EE']['weights'] #60.0 #30.0
            REE = self.net_dict[pop]['conn_dict_EE']['mask']['circular']['radius'] #0.2
            WEI = self.net_dict['layer2_inh']['conn_dict_EI']['weights'] #-30.0
            RIE = self.net_dict[pop]['conn_dict_IE']['mask']['circular']['radius'] #0.2
            #REI = self.net_dict['layer2_inh']['conn_dict_EI']['mask']['circular']['radius'] #0.4
            WIE= self.net_dict[pop]['conn_dict_IE']['weights'] #40.0
           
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
            topp.ConnectLayers(self.layer_l2,self.layer_l2,conn_dict_EE)
            #EXC to INH
            conn_dict_IE = self.net_dict[pop]['conn_dict_IE']
            topp.ConnectLayers(self.layer_l2,self.layer_l2_inh,conn_dict_IE)           
            #INH to EXC
            conn_dict_EI = self.net_dict['layer2_inh']['conn_dict_EI']
            topp.ConnectLayers(self.layer_l2_inh,self.layer_l2,conn_dict_EI)    
            #INH-INH

            topp.ConnectLayers(self.layer_l2_inh,self.layer_l2_inh,conn_dict_II)
            




    def create_connect_input(self, pop):

        if pop == 'layer2' or pop == 'action':
            inp = self.net_dict['layer2']['ext_inputs']
            # inhomogneous input to layer2: different noise level for rest and exploration
            if inp['model']== "inhomogeneous_poisson_generator":
                if not self.sim_dict['fixed_trial_time']:
                    print("THE POISSON GENERATOR WILL NOT WORK WITH VARIABLE TRIAL TIME!")
                    quit()
                else:
                    explore_len=self.sim_dict["trial_params"]['max_tr_dur'][0]
                    rest_len=self.sim_dict["trial_params"]['max_tr_dur'][1]
                    full_times_list =[]
                    full_values_list=[]
                    tmp2= 0.1
                    
                indexer = []
                
                for i in range(int(self.sim_dict['explore']["num_of_explore_phases"])):
                    indexer += [0] * int(self.sim_dict['explore']["trials_per_explore"])
                    indexer += [1] * int(self.sim_dict['rest']["trials_per_rest"])
                    
                for i in indexer:
                    if i == 0:
                        full_times_list.append(float(tmp2))
                        tmp2 += explore_len
                        full_values_list.append(float(inp['model_params']['rate_explore']))
                    else:
                        full_times_list.append(float(tmp2))
                        tmp2 += rest_len
                        full_values_list.append(float(inp['model_params']['rate_rest']))
                
                if self.net_dict[pop]['inp_conn']['conn_spec']['rule'] == 'all_to_all':
                    inp_id = nest.Create("inhomogeneous_poisson_generator", n = 1)
                else:              
                    inp_id = nest.Create("inhomogeneous_poisson_generator", n = len(self.pop_dict[pop]['ids']))
                	
                nest.SetStatus(inp_id, {'rate_times': full_times_list, 'rate_values': full_values_list}) 
                nest.Connect(inp_id, self.pop_dict[pop]['ids'], self.net_dict[pop]['inp_conn']['conn_spec']['rule'])        
        elif pop == 'place':
            self.Path_input_place_cells()

        elif '->' in self.net_dict[pop]['targets']:
            #to set to fire for a short time period after reaching goal, which is at the end of explore trial here:
            explore_len = self.sim_dict["trial_params"]['max_tr_dur'][0]
            total_rest_len = self.sim_dict["trial_params"]['max_tr_dur'][1] * self.sim_dict['rest']["trials_per_rest"]
            dopamine_times_list_tmp = []
            dopamine_times_list=[]
            start_explore = 0.0
            rate_dopamine = 2000.0

            for i in range(int(self.sim_dict['explore']["num_of_explore_phases"])):
                temp_t = [(i+1)*explore_len+start_explore  for i in range(int(self.sim_dict['explore']["trials_per_explore"]))] 
                dopamine_times_list_tmp.extend(temp_t )
                start_explore += temp_t[-1] + total_rest_len
            #print(dopamine_times_list_tmp)

            for elem in dopamine_times_list_tmp:
                dopamine_times_list.append(elem)
                # Append the element plus 20
                dopamine_times_list.append(elem + 20.0)
            
            #dopamine_times_list = [item for elem in dopamine_times_list_tmp for item in (elem, elem + 20)]
            rate_vector = [float(rate_dopamine) if i % 2 == 0 else float(0.0) for i in range(int(len(dopamine_times_list)))]
            print(dopamine_times_list, rate_vector)
            inp_id = nest.Create("inhomogeneous_poisson_generator", n = 1)
            nest.SetStatus(inp_id, {'rate_times': dopamine_times_list , 'rate_values': rate_vector }) 
            nest.Connect(inp_id, self.pop_dict[pop]['ids'], self.net_dict[pop]['inp_conn']['conn_spec']['rule']) 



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

        for idx, n_id in enumerate(self.pop_dict['action']['ids']):
            fl_id.write('{}\t{}\t{}\n'.format(n_id, action_dir[0, idx], action_dir[1, idx]))

        fl_id.close()


    def compute_act_pop_wmat(self, scale=1):

        print('Connection weights got stronger %f folds.' % scale)

        psi = self.net_dict['action']['orientation_sel_dic']['exp_coef']
        winh = self.net_dict['action']['orientation_sel_dic']['winh']
        wexc = self.net_dict['action']['orientation_sel_dic']['wexc']
        N = len(self.pop_dict['action']['ids'])

        dir_angle = self.pop_dict['action']['prop_dic']['action_phase'].reshape(-1, 1)
        w_phase_dep = np.exp(psi * np.cos(dir_angle.repeat(N, axis=1) - dir_angle.T.repeat(N, axis=0)))
        w_phase_dep[np.arange(N), np.arange(N)] = 0
        w_phase_dep = w_phase_dep / w_phase_dep.sum(axis=1)[0]
        self.w_mat_action = winh / N + wexc * w_phase_dep
        self.w_mat_action[np.arange(N), np.arange(N)] = 0
        self.w_mat_action = self.w_mat_action * scale

    def IDs_action_along_chain(self):
        # REMEMBER that theta 0 is (x,y)=(0,1) and the phase increases clockwise 
        act_gids = self.pop_dict['action']['ids']
        action_dir = self.pop_dict['action']['prop_dic']['action_phase']
        min_act_gids = min(act_gids)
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
            print(f'action_dir {action_dir }')
            #print(closest_indices)
           # print(temp_diff)
            print(f'path_dir {path_dir}')
            #print(act_gids)
            path_act_gids[j] = np.array(act_gids)[closest_indices]
            print(f'path_act_gids : {path_act_gids}')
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
        min_act_gids = min(act_gids)

        conns = nest.GetConnections(self.pop_dict['action']['ids'], self.pop_dict['action']['ids'])
        for c in conns:
            pre = c[0] - min_act_gids
            post = c[1] - min_act_gids
            
            nest.SetStatus([c], {'weight': self.w_mat_action[post, pre]})
     
    def disconnect_border(self):
        border_ids = self.pop_dict['border']['ids']
        
        obs_ids = []
        try:
            obs_ids = self.pop_dict['obstacle']['ids']
        except KeyError:
            obs_ids = [] # TODO can probably rewrite this using .get()

        # This gets the ids in sets of three, which correspond 
        # to the three border cells on each boundary of the 
        # environment (corner + wall + corner)
        border_id_blocks = [[border_ids[i - 1], border_ids[i], border_ids[i+1]] for i in range(0, 8, 2)]
        phase = 0
        for selected_border_ids in border_id_blocks:
            # Get actions cells for current phase, then increment phase
            # for the next set of desired action cells
            selected_action_ids = self.disconnect_border_finder(phase)
            conn_tmp = nest.GetConnections(selected_border_ids, selected_action_ids)
            nest.SetStatus(conn_tmp, {'weight': 0.0})
            phase += np.pi / 2
            phase %= 2*np.pi
        
        
        phase = np.pi
        for obs_id in obs_ids:
            selected_action_ids = self.disconnect_border_finder(phase)
#            print('OBS ID: {}'.format(obs_id))
#            print('ACTION IDS: {}'.format(selected_action_ids))
#            print('PHASE: {}'.format(phase))
            conn_tmp = nest.GetConnections([obs_id], selected_action_ids)
            nest.SetStatus(conn_tmp, {'weight': 0.0})
            phase += np.pi / 2
            phase %= 2*np.pi # reset at boundary
        
    # gets the action cells associated with the given phase (direction)
    # TODO: consider atan rewrite
    def disconnect_border_finder(self, phase, trg='action'):
        if phase == 0:
            sel_dir = (np.abs(self.pop_dict[trg]['prop_dic']['action_phase'] - phase) < np.pi / 2) | (
                    np.abs(self.pop_dict[trg]['prop_dic']['action_phase'] - phase) > 3 * np.pi / 2)
            sel_trg_id = np.array(self.pop_dict[trg]['ids'])[sel_dir]
        else:
            sel_dir = np.abs(self.pop_dict[trg]['prop_dic']['action_phase'] - phase) < np.pi / 2
            sel_trg_id = np.array(self.pop_dict[trg]['ids'])[sel_dir]
        return sel_trg_id.tolist()
        

    def connect_devices(self, pop):
        self.pop_dict[pop]['recorder'] = {}
        sinks = self.net_dict[pop]['sinks']
        for s_ in sinks.keys():
            if 'spike' in s_:
                if 'params' in sinks[s_]:
                    p_dic = sinks[s_]['params']
                else:
                    p_dic = {'withgid': True, 'withtime': True, 'to_memory': False, 'to_file': True,
                             'use_gid_in_filename': False, 'label': os.path.join(self.data_path, pop)}
                s_id = nest.Create(s_, params=p_dic)
                nest.Connect(self.pop_dict[pop]['ids'], s_id)

            elif 'weight' in s_:
                if 'params' in sinks[s_]:
                    w_rec = nest.Create(s_, params=sinks[s_]['params'])
                else:
                    p_dic = {'withgid': True, 'withtime': True, 'to_memory': False, 'to_file': True,
                             'use_gid_in_filename': False, 'label': os.path.join(self.data_path, pop)}
                s_id = nest.Create(s_, params=p_dic)
                
                if pop != "action":
                    if pop == 'layer2':
                        p_dic2 = {'withgid': True, 'withtime': True, 'to_memory': False, 'to_file': True, 
                                  'use_gid_in_filename': False, 'label': os.path.join(self.data_path, "l2-l2")}
                        s_id2 = nest.Create(s_, params=p_dic2)                        
                        syn_name = self.net_dict[pop]['conn_dict_EE']['synapse_model']+ "_" + pop
                        nest.CopyModel(self.net_dict[pop]['conn_dict_EE']['synapse_model'], syn_name,
                                   {'weight_recorder': s_id2[0]})
                        syn_name_chain = self.net_dict[pop]['chain_conn']['syn_spec']["model"]+"_chain"
                        nest.CopyModel(self.net_dict[pop]['chain_conn']['syn_spec']["model"], syn_name_chain,
                                   {'weight_recorder': s_id2[0]})
                        self.net_dict[pop]['chain_conn']['syn_spec']["model"] = syn_name_chain
                        self.net_dict[pop]['conn_dict_EE']['synapse_model'] = syn_name
                       # print(syn_name)
                        self.pop_dict[pop]['recorder'] = {'weight_pl-l2': deepcopy(s_id2)}
                    if pop != 'place':
                        syn_name = self.net_dict[pop]['trg_conn']['syn_spec']['model']+ "pop" + pop
                        nest.CopyModel(self.net_dict[pop]['trg_conn']['syn_spec']['model'], syn_name,
                                   {'weight_recorder': s_id[0]})
                       # print(syn_name)           
                        self.net_dict[pop]['trg_conn']['syn_spec']['model'] = syn_name
                    if pop=='place':
                        p_dic3 = {'withgid': True, 'withtime': True, 'to_memory': False, 'to_file': True, 
                                  'use_gid_in_filename': False, 'label': os.path.join(self.data_path, "place-l2")}
                        s_id3 = nest.Create(s_, params=p_dic3)
                        syn_name = self.net_dict[pop]['trg_conn']['syn_spec']['model'] + "_" + pop
                        nest.CopyModel(self.net_dict[pop]['trg_conn']['syn_spec']['model'], syn_name,
                                   {'weight_recorder': s_id3[0]})
                        self.net_dict[pop]['trg_conn']['syn_spec']['model'] = syn_name
                        
                        self.pop_dict[pop]['recorder'] = {'weight_pl-l2': deepcopy(s_id3)}
            self.pop_dict[pop]['recorder'] = {s_: deepcopy(s_id)}

    def save_initial_weights(self):

        f_id = open(os.path.join(self.data_path, 'initial_weights.dat'), 'w')
        f_id.write('pre\tpost\tweight\n')
        conns = nest.GetConnections()
        for row in conns:
            stat_tmp = nest.GetStatus([row])[0]
            f_id.write('{}\t{}\t{}\n'.format(stat_tmp['source'], stat_tmp['target'], stat_tmp['weight']))
        f_id.close()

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
            if pop == 'layer2':
                self.Neuron_chain()
#            if pop == 'layer2':
#                self.compute_l2_wmat()
#            if pop == 'border' or pop == 'obstacle':
#                self.disconnect_border(pop)
        #print("Configuring " + pop + "->action connections...")
#        self.disconnect_border_action()
       # self.disconnect_border()
        

    def setup(self):

        self.setup_nest()
        self.create_network()
        print( "#### network is created ######" )
        self.save_initial_weights()
        print( "#### Initial Weights are saved  ######" )
        self.plot_layers()
        print( "#### Grid plots   ######" )
        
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





    def disconnect_place_input(self):
        place_ids = self.pop_dict['place']['ids']
        layer2_ids = self.pop_dict['layer2']['ids']
        
        conn_pl2 = nest.GetConnections(place_ids, layer2_ids)
        nest.SetStatus(conn_pl2, {'weight':0.0})
    
    def connect_const_input(self):
        
        inp_dict = self.net_dict["layer2"]["noise_inp"]
        noise_inp = nest.Create("poisson_generator")
        l2_ind = self.pop_dict["layer2"]["ids"]
        noise_inp.set(rate=inp_dict["rate"])
        nest.Connect(noise_inp, l2_ind, syn_spec = {"weight":inp_dict["weight"]})
        
  
    
    def setup_rest(self, trial):
        
        """
        Disconnect place cell input
        Run simulation
        again connect place cell input.
        """
        self.save_weights(trial)
        self.setup_nest()
        print("Disconnecting place cell input")
        self.disconnect_place_input()
        print("Connecting poisson generator")
        self.connect_const_input()        

