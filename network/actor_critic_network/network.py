  #!/usr/bin/env python3

import nest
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
from network_initializer import NetworkInitializer
from exc_inh_network import internal_connections_map, connect_exc_inh_network
from environment import Environment

class Network(NetworkInitializer):
    """ 
    Handles the setup of the network and
    provides functions to connect the network and devices.

    Arguments
    ---------
    sim_dict: dict
        dictionary containing all parameters specific to the simulation
        such as the directory the data is stored in and the seeds
        (see: sim_params.json)
    net_dict: dict
         dictionary containing all parameters specific to the neurons
         and the network (see: network_params.json)
    env_dict: dict
        dictionary containing all parameters specific to the environment, such as 
        environment shape and obstacle locations (see: env_params.json)
    plot_projections: bool
        Whether to plot neuron layers and their targets


    Keyword Arguments
    -----------------
    stim_dict (Doesn't apply here, should change accordingly!)
        dictionary containing all parameter specific to the stimulus
        (see: stimulus_params.py)
    """

    def __init__(self, sim_dict, net_dict, env_dict, plot_projections=False):

        super().__init__(sim_dict, net_dict, env_dict)  
        self._create_network()
        self.env = Environment(self.env_dict, self.net_dict, self.pop_dict)
        self._create_connections()
        print( "#### network is created ######" )
        self.save_initial_weights()
        if plot_projections:
            self.plot_layers(self.pop_dict)

    def _create_pop(self, pop):
      
        par_rnd_dic = self.net_dict[pop]['mdl_par_rand']
        if self.net_dict[pop]['arange_spatial']:
            topp_dic, pop_ids = self._create_topological_pop(pop)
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
            self.id_center_l2 = nest.FindNearestElement(self.pop_dict[pop]['ids'],[0.,0.])[0]
        if pop == 'layer2_inh' :
            nest.SetStatus(self.pop_dict[pop]['ids'], {'tau_minus': self.net_dict['layer2']['tau_minus_IE']})
            self.id_center_l2_inh = nest.FindNearestElement(self.pop_dict[pop]['ids'],[0.,0.])[0] 
        
        if pop == 'context':
            nb_contexts = int(self.net_dict[pop]["cells_prop"]["nb_contexts"])
            nb_neurons = int(self.net_dict[pop]['num_neurons']/nb_contexts)
            self.pop_dict[pop]['context_ids'] = []
            for i in range(nb_contexts):
                self.pop_dict[pop]['context_ids'].append(self.pop_dict[pop]['ids'][i*nb_neurons:(i+1)*nb_neurons])
            print(f"\nSplit context list: {self.pop_dict[pop]['context_ids']}\n")

        if '->' in self.net_dict[pop]['targets']:
            self._setup_neuromodulation(pop)
            
    def _create_topological_pop(self, pop):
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
            
            print(f"{pop}_centers",self.cell_centers)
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

        pop_ids = layer.tolist()

        locations = np.array(nest.GetPosition(layer))
        #print(locations)
        topp_info = dict(positions=locations)

        self.xmin = locations[:, 0].min()
        self.xmax = locations[:, 0].max()

        self.ymin = locations[:, 1].min()
        self.ymax = locations[:, 1].max()

        self._write_id_pos_file(pop_ids, locations, pop)

        
        return topp_info, layer
        #return topp_info, pop_ids

    def _setup_neuromodulation(self, pop):
        # IT is called in CREAT_POP for the dopaminergic neurons  and connect them through the Vol_trans to the STDP_dopamine synapses
        pre_pop = self.net_dict[pop]['targets'].split('->')[0]
        post_pop = self.net_dict[pop]['targets'].split('->')[1]
        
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

    
    def _connect_devices(self, pop):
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


    def _connect_populations(self, pop):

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


            nest.Connect(self.pop_dict[pop]['ids'],self.pop_dict['layer2']['ids'], cdict, sdict)


        # CONNECT LAYER2 TO LAYER2 AND TO LAYER2_INH
        elif pop=="layer2": 
            
           connect_exc_inh_network(self.net_dict, self.pop_dict, balanced_condition=False)
            
        elif trg!='action' and ('->' not in trg) and pop not in ['place', 'layer2', 'layer2_inh', 'action', 'context']:
            nest.Connect(
                self.pop_dict[pop]['ids'],
                trg_ids = self.pop_dict[trg]['ids'],
                conn_spec=self.net_dict[pop]['trg_conn']["conn_spec"],
                syn_spec=self.net_dict[pop]['trg_conn']["syn_spec"] 
            )


    def _create_connect_input(self, pop):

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
    
  
    def _assign_action(self):

        a0 = self.net_dict['action']['orientation_sel_dic']['mov_step']
        N = len(self.pop_dict['action']['ids'])
        dir_angle = np.linspace(0, np.pi * 2 * (1 - 1 / N), N)
        action = np.vstack((np.sin(dir_angle), np.cos(dir_angle)))
        self.pop_dict['action']['prop_dic']['action_vec'] = action
        self.pop_dict['action']['prop_dic']['action_phase'] = dir_angle

        self._write_id_phase_to_file()


    def _compute_act_pop_wmat(self, scale=1):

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

    def _set_act_pop_wmat(self):

        act_gids = self.pop_dict['action']['ids']
        min_act_gids = int(min(act_gids.tolist()))

        conns = nest.GetConnections(self.pop_dict['action']['ids'], self.pop_dict['action']['ids'])
        connection_status = nest.GetStatus(conns)
        for i , c in enumerate(conns):
            pre = connection_status[i]["source"] - min_act_gids
            post = connection_status[i]["target"] - min_act_gids
            
            nest.SetStatus(c, {'weight': self.w_mat_action[post, pre]})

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

    def Calc_Place_rates(self , x , y):
        
        num_neurons_place = self.net_dict['place']['num_neurons']
        num_points = len(x)
        rates_place_cells = np.zeros((num_neurons_place, num_points))
        x = np.array(x)
        y =np.array(y)
        place_locs = nest.GetPosition(self.pop_dict['place']['ids'])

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
        
    def Calc_and_set_Border_rates(self,start_t,x,y):
        
        start_t += 0.1
        num_neurons_border = self.net_dict['border']['num_neurons']
        inp_id = self.pop_dict['border']['input_id']
        rates_border_cells = self.net_dict['border']['cells_prop']['max_fr']
        
        for i in range(num_neurons_border):
            if x> self.env.borders_box[i][0] and x< self.env.borders_box[i][1] and y>self.env.borders_box[i][2] and y<self.env.borders_box[i][3]:
                nest.SetStatus(inp_id[i], {'rate_times': [start_t], 'rate_values': [rates_border_cells] })
            else:
                nest.SetStatus(inp_id[i], {'rate_times': [start_t], 'rate_values': [0.0] })
    
    def calc_and_set_obs_rates(self, start_t, x, y):
        
        start_t += 0.1
        num_neurons_obs = self.net_dict['obstacle']['num_neurons']
        inp_id = self.pop_dict['obstacle']['input_id']
        rates_obs_cells = self.net_dict['obstacle']['cells_prop']['max_fr']
        
        for i in range(num_neurons_obs):
            if x> self.env.obs_box[i][0] and x< self.env.obs_box[i][1] and y>self.env.obs_box[i][2] and y<self.env.obs_box[i][3]:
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

    
    def reset_action_neurons(self):
        # Get the resting potential (V_rest)
        model = self.net_dict["action"]["model"]
        V_rest = nest.GetDefaults(model)["E_L"]

        # Reset the voltages of all neurons
        nest.SetStatus(self.pop_dict['action']['ids'], {"V_m": V_rest , "I_e" :0.0})

        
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

  
    def update_placecells_fr(self):

        spatial_sig = 0.2
        avg_fr = self.net_dict['place']['spatial_prop']['max_fr']

        ids = self.pop_dict['place']['input_id']
        pos = self.pop_dict['place']['prop_dic']['positions']

        fr_vec = np.array(pos) - np.array(self.curr_pos).reshape(1, 2).repeat(len(ids), axis=0)
        fr_vec = avg_fr * np.exp(-(fr_vec ** 2).sum(axis=1) / (spatial_sig ** 2))

        for idx, val in enumerate(fr_vec):
            nest.SetStatus([ids[idx]], {'rate': val})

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

    def _create_network(self):
        self.pop_dict = {}
        for pop in self.net_dict.keys():
            # Creating populations of neurons
            if self.net_dict[pop]['num_neurons'] > 0:
                print('%%%%%%% Creating '+pop+'%%%%%')
                self.pop_dict[pop] = {}
                self._create_pop(pop)

            if pop == 'action':
                # Assigning actions vectors to action neurons
                self._assign_action()

    def _create_connections(self):
        for pop in self.net_dict.keys():
            self._connect_devices(pop)
            # Connecting populations to populations
            print("Connecting "+pop)
            self._connect_populations(pop)
            print("Creat_connect_input_to "+pop)
            self._create_connect_input(pop)
            if pop == 'action':
                self._compute_act_pop_wmat(scale=7)
                self._set_act_pop_wmat()
                print(" set the ring internal connections")
            if pop == 'layer2':
                if self.net_dict['place']['forced_path'] == 'Mixed' or self.net_dict['place']['forced_path'] == 'Forced':
                    self.Neuron_chain()
                #self.rest_chain_reactor()
            if pop == 'obstacle':
                print("Preparing Obstacle firing fields.......")
                self.env.assign_obs_firing_field()

        internal_connections_map(self.net_dict, 
                                 self.pop_dict['layer2']['ids'], 
                                 self.pop_dict['layer2_inh']['ids'], 
                                 self.data_path)
        if self.net_dict['place']['forced_path'] != 'Forced':
            self.env.assign_border_firing_field()
            self.env.initialize_border()
