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

class NetworkInitializer:
    """
    Creates paths, loads necessary data, and sets up Nest.

    Arguments
    ---------
    sim_dict
        dictionary containing all parameters specific to the simulation
        such as the directory the data is stored in and the seeds
        (see: sim_params.json)
    net_dict
         dictionary containing all parameters specific to the neurons
         and the network (see: network_params.json)
    env_dict
        dictionary containing all parameters specific to the environment, such as 
        environment shape and obstacle locations (see: env_params.json)

    """

    def __init__(self, sim_dict, net_dict,env_dict):

        self.sim_dict = deepcopy(sim_dict)
        self.net_dict = deepcopy(net_dict)
        self.env_dict=deepcopy(env_dict)
        self.sim_env = env_dict['sim_env']
        self._rem_zero_pop()
        self._create_dir_('data_path')
        # *:Iterating over all contents of the following expression (here is list).
        self._create_dir_('fig_path')
        self._istest_(False)
        self._remove_existing_gdffiles_()
        self._setup_nest()
        self._load_trial_data()

        
        self.sim_interval = [0]
        self.curr_pos = np.array([0., 0.])
        self.rat_pos = [self.curr_pos]
        self.rat_pos_all = [self.curr_pos]
        self.epsilon = 1e-4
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

    def _setup_nest(self):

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

    def _rem_zero_pop(self):
        zero_list = []
        for pop in self.net_dict.keys():
            if self.net_dict[pop]['num_neurons'] == 0:
                zero_list.append(pop)
        for pop in zero_list:
            del self.net_dict[pop]
    
    
    def _load_trial_data(self):
        
        self.trial_type = []
        self.max_tr_dur =[]
        self.t_inits = []

        file_path=os.path.join(self.data_path, "trials_params.dat")
        with open(file_path, "r") as f:
            reader = csv.DictReader(f, delimiter="\t")
            
            for row in reader:
                # Append each column's value to its respective list
                self.trial_type.append(row["trial_type"])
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
    
    def _write_id_pos_file(self, ids, pos, pop):

        f_id = open(os.path.join(self.data_path, pop + 'ID_pos.dat'), 'w')
        f_id.write('id\tx\ty\tTauxLamBox\tTauyKapBoy\trep_type\tmax_fr\n')

        for idx, nid in enumerate(ids):
            f_id.write('{}\t{}\t{}\t{}\t{}\t{}\t{}\n'.format(nid, pos[idx, 0], pos[idx, 1], self.cell_props[idx][0],
                                                             self.cell_props[idx][1], self.cell_props[idx][2],
                                                             self.cell_props[idx][3]))

        f_id.close()
        
        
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
                    
    def plot_layers(self, pop_dict):

        layer_pl = pop_dict['place']['ids']
        layer_l2 = pop_dict['layer2']['ids']
        layer_l2_inh = pop_dict['layer2_inh']['ids']

        fig_p = self.fig_path
        ctr_pl = nest.FindCenterElement(layer_pl)
        ctr_l2=nest.FindCenterElement(layer_l2)
        ctr_l2_inh = nest.FindCenterElement(layer_l2_inh)
        
        #print(ctr_l2)
        # Get all connections involving ctr_l2
        connections_to_layer2 = nest.GetConnections(ctr_l2, layer_l2)
        connections_to_layer2_inh = nest.GetConnections(ctr_l2, layer_l2_inh)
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
        connections_to_layer2_from_inh = nest.GetConnections(ctr_l2_inh, layer_l2)
        connections_to_layer2_inh_from_inh = nest.GetConnections(ctr_l2_inh, layer_l2_inh)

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

        connections_from_layer2 = nest.GetConnections( layer_l2,ctr_l2)
        connections_from_layer2_inh = nest.GetConnections( layer_l2,ctr_l2)
        conn_info = nest.GetStatus(connections_from_layer2)
        #print(conn_info)

        # Retrieve weights from connection objects
        weights_from_layer2 = [nest.GetStatus(conn, 'weight')[0] for conn in connections_from_layer2]
        weights_from_layer2_inh = [nest.GetStatus(conn, 'weight')[0] for conn in connections_from_layer2_inh]

        # Calculate averages
        avg_weights_from_layer2 = sum(weights_from_layer2) / len(weights_from_layer2) if weights_from_layer2 else 0
        avg_weights_from_layer2_inh = sum(weights_from_layer2_inh) / len(weights_from_layer2_inh) if weights_from_layer2_inh else 0

        # Repeat for ctr_l2_inh
        connections_from_layer2_from_inh = nest.GetConnections(layer_l2,ctr_l2_inh)
        connections_from_layer2_inh_from_inh = nest.GetConnections(layer_l2,ctr_l2_inh)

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



        fig1=nest.PlotLayer(layer_pl)
        nest.PlotTargets(ctr_pl,layer_l2,fig=fig1,
                src_size=250, tgt_color='red', tgt_size=20, mask_color='red')
        plt.savefig(fig_p+"/Place_to_l2.png")
        
        fig2=nest.PlotLayer(layer_l2)
        nest.PlotTargets(ctr_l2,layer_l2,fig=fig2,
                src_size=250, tgt_color='red', tgt_size=20, mask_color='red')
        #first chain connection


        if "context" in pop_dict.keys():
            colors = ['orange', 'yellow']
            context_ids_split = pop_dict["context"]['context_ids']
            for i, context_ids in enumerate(context_ids_split):
                
                conns = nest.GetConnections(source=context_ids)
                targets = nest.GetStatus(conns, "target")
                # Keep only targets that belong to layer_l2
                layer_ids = layer_l2.tolist()
                context_targets_l2 = list(set(targets).intersection(layer_ids))
    
                # Use already-stored positions instead of nest.GetPosition
                all_positions = pop_dict['layer2']['prop_dic']['positions']  # numpy array of [x,y]
                min_l2_id = min(layer_ids)
                
                target_x = [all_positions[t - min_l2_id][0] for t in context_targets_l2]
                target_y = [all_positions[t - min_l2_id][1] for t in context_targets_l2]
                
                fig2.axes[0].scatter(target_x, target_y, c=colors[i], s=30, zorder=5, label=f'Targets Context {i}')
            fig2.axes[0].legend()
        
        plt.savefig(fig_p+"/l2_l2.png")
        
        fig3 = nest.PlotLayer(layer_l2_inh)
        nest.PlotTargets(ctr_l2_inh,layer_l2,fig=fig3,
                src_size=250, tgt_color='red', tgt_size=20, mask_color='red')
        nest.PlotTargets(ctr_l2_inh,layer_l2_inh,fig=fig3,
                src_size=250, tgt_color='black', tgt_size=20, mask_color='black')
        plt.savefig(fig_p+"/l2inh_l2.png")
        
        
        fig4 = nest.PlotLayer(layer_l2)
        nest.PlotTargets(ctr_l2,layer_l2,fig=fig4,
                src_size=250, tgt_color='red', tgt_size=20, mask_color='red')
        nest.PlotTargets(ctr_l2,layer_l2_inh,fig=fig4,
                src_size=250, tgt_color='black', tgt_size=20, mask_color='black')
        plt.savefig(fig_p+"/l2_l2inh.png")