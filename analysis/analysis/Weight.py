"""
this file plots vector fields
"""
import os
import copy
import json
import pandas as pd
import numpy as np
import networkx as nx
from scipy import stats
import matplotlib.pyplot as plt
from .SpikefileNest import SpikefileNest
from .PlotHelper import add_goal_zone,add_starting_point, add_obstacles
from collections import defaultdict
from matplotlib.colors import ListedColormap, BoundaryNorm
import matplotlib.colors as mcolors
import csv
from matplotlib.colors import Normalize
# layer2_to_action : delta_w_helper , calc_delta_W, plot_deltaW 
# layer2_layer2_vector_sum_of_deltaW_at_each_node: Plot_weight_graph_layer2(vector), Calc_deltaw(calls weight_change_in_layer2), creat_vector_field_layer2
# chain_layer2_deltaW:


class Weight():
    """
    Represents a weight file. This is used for visualizing the connections between
    spatially distributed cell populations (i.e. place/grid) and the action cell population.
    """

    def __init__(self, data_path, filename, fig_path=None, times=[0], quiet=False):
        if not quiet:
            print("Starting connections weights data from {} ...\n".format(filename))
        self.file_path = os.path.join(data_path, filename)
        self.data_path = data_path
        if not os.path.exists(self.file_path) and not quiet:
            print('Could not find {}. Check whether the data file exists'
                  ' and whether the path to the file is correct!'.format(filename))
        if fig_path is not None:
            if not os.path.exists(fig_path):
                os.makedirs(fig_path)
        self.fig_path = fig_path
        self.read_sim_data()
        self.get_trial_data()
        # Used to rewrite the environment limits to start from 0
        env_limits = self.env_dict['environment']['openfield']
        self.hide_goal = self.env_dict['environment']['goal']['hide_goal']
        self.h_limit = [env_limits['xmin_position'], env_limits['xmax_position']]
        self.v_limit = [env_limits['ymin_position'], env_limits['ymax_position']]
        self.h_label = [0, self.h_limit[1] - self.h_limit[0]]
        self.v_label = [0, self.v_limit[1] - self.v_limit[0]]
        
        self.times = times
        
    '''
    Loads time-trial information so that accurate goal zones can be
    plotted for simulations which have multiple goal zones.
    '''
    def get_trial_data(self, loc_filename='locs_time.dat', tr_filename='trials_params.dat'):
        tr_times = pd.read_csv(os.path.join(self.data_path, loc_filename), sep='\t', header=0)
        tr_times.drop(['x', 'y'], axis=1, inplace=True)
        self.tr_start_times = tr_times.drop_duplicates(subset='trial', keep='first').set_index('trial')
        self.tr_end_times = tr_times.drop_duplicates(subset='trial', keep='last').set_index('trial')
        self.tr_params = pd.read_csv(os.path.join(self.data_path, tr_filename), sep='\t', header=0)
        self.num_trials = len(self.tr_start_times )
        
    def get_trial_from_t(self, spike_time):
        spike_time /= 1000  # Convert from ms to s
        trial = 1
        for time in self.tr_start_times.time:
            if time < spike_time:
                trial += 1
            else:
                return trial
        return trial


    def read_sim_data(self, data_path='../network', sim_file='sim_params_separated.json', env_file='env_params.json'):
        """
        reads the simulation parameters from the json file

        Parameters
        ----------
        data_path : string, optional
            The directory which contains the sim_params file. The default is '../openfield'.
        sim_file : string, optional
            Filename of the sim_param file. The default is 'sim_params.json'.
        env_file: string, optional
            Filename of the environment parameter file. default is 'env_params.json'
        Returns
        -------
        None.

        """
        self.sim_file_path = os.path.join(data_path, sim_file)
        with open(self.sim_file_path, "r") as f:
            self.sim_dict = json.load(f)
        self.env_file_path = os.path.join(data_path, env_file)
        with open(self.env_file_path, "r") as f:
            self.env_dict = json.load(f)
            

    def read_files(self, cell_type='layer2', quiet=False):

        csv_flag = True
        if csv_flag:
            if cell_type == 'border':
                print('\tWeight: Reading weight file: {}\n'.format(cell_type))
                file_path = os.path.join(self.data_path, 'border-0.csv')
                
                # Read the CSV with correct settings
                data = pd.read_csv(
                    self.file_path,
                    sep='\t', 
                    comment='#',  # Ignore metadata lines starting with #
                    skiprows=2,    # Skip metadata and column name row
                    header=0, 
                    names=['sender', 'time_ms', 'weights', 'targets', 'receptors', 'ports'],  # Explicit column names
                    dtype={
                        'sender': 'Int64',
                        'time_ms': 'float64',
                        'weights': 'float64',
                        'targets': 'Int64',
                        'receptors': 'Int64',
                        'ports': 'Int64',
                    }
                )
                # Rename columns
                data.rename(columns={'sender': 'pre', 'targets': 'post', 'time_ms': 'time', 'weights': 'weight'}, inplace=True)

                # Drop unwanted columns
                data.drop(columns=['receptors', 'ports'], inplace=True)

                data = data.apply(pd.to_numeric, errors='coerce')
                data = data.astype({'pre': 'int64', 'post': 'int64', 'time': 'float64', 'weight': 'float64'})

                # Drop rows with NaN in any column if needed
                data.dropna(inplace=True)

                # Assign to the border data attribute
                self.data_border = data
                w_min = data['weight'].min()
                w_max = data['weight'].max()
                self.w_range_border = np.array([w_min, w_max])

            else:
                print('\tWeight: Reading weight file: {}\n'.format(self.file_path))
                
                # Read the CSV with correct settings
                data = pd.read_csv(
                    self.file_path,
                    sep='\t', 
                    comment='#',  # Ignore metadata lines starting with #
                    skiprows=2,    # Skip metadata and column name row
                    header=0, 
                    names=['sender', 'time_ms', 'weights', 'targets', 'receptors', 'ports'],  # Explicit column names
                    dtype={
                        'sender': 'Int64',
                        'time_ms': 'float64',
                        'weights': 'float64',
                        'targets': 'Int64',
                        'receptors': 'Int64',
                        'ports': 'Int64',
                    }
                )
                # Rename columns
                data.rename(columns={'sender': 'pre', 'targets': 'post', 'time_ms': 'time', 'weights': 'weight'}, inplace=True)

                # Drop unwanted columns
                data.drop(columns=['receptors', 'ports'], inplace=True)
                data = data.apply(pd.to_numeric, errors='coerce')
                data = data.astype({'pre': 'int64', 'post': 'int64', 'time': 'float64', 'weight': 'float64'})

                # Drop rows with NaN in any column if needed
                data.dropna(inplace=True)

                # Assign to the main data attribute
                self.data = data
                w_min = data['weight'].min()
                w_max = data['weight'].max()
                self.w_range = np.array([w_min, w_max])
        else:
            print('\tWeight: Reading weight file: {}\n'.format(self.file_path))
                    
                    # Read the CSV with correct settings
            data = pd.read_csv(
                self.file_path,
                sep='\t',  # Tab-separated file
                header=None,  # No header in the file
                names=['time', 'pre', 'post', 'weight'],  # Custom column names
                dtype={
                    'time': 'float64',
                    'pre': 'Int64',
                    'post': 'Int64',
                    'weight': 'float64'
                }
            )
            
            # Handle potential NaN values due to parsing issues
            data = data.dropna()
            # Ensure the correct data types (optional but safe)
            data = data.astype({'pre': 'int64', 'post': 'int64', 'time': 'float64', 'weight': 'float64'})
            # Assign the processed data to the instance attribute
            self.data = data
            # Calculate the weight range (min and max)
            w_min = data['weight'].min()
            w_max = data['weight'].max()
            self.w_range = np.array([w_min, w_max])

        
        
        
        # LOAD TRIAL DATA
        self.trial_type = []
        self.max_tr_dur =[]
        self.t_inits = []
        file_name="trials_params.dat"
        file_path = os.path.join(self.data_path, file_name)
        
        with open(file_path, "r") as f:
            reader = csv.DictReader(f, delimiter="\t")
            
            for row in reader:
                # Append each column's value to its respective list
                self.trial_type.append(row["type"])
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


        if cell_type == 'layer2':
            self.get_init_ws(quiet=quiet)
            self.get_action_vecs(quiet=quiet)	
            self.get_layer2_firing_fields()
            self.pre_ids= self.l2_fields.id.values
            self.place_locs = self.l2_locs 
            
        if cell_type == 'border':
            #self.get_init_ws(quiet=quiet)
            self.get_action_vecs(quiet=quiet)
            self.post_ids_border = self.post_ids	
            self.get_border_firing_fields()
            self.pre_ids_border = self.border_fields.id.values
            print('self.pre_ids_border',self.pre_ids_border)
            self.place_locs = np.concatenate((self.l2_locs, self.border_locs), axis=0)

        if cell_type == 'place_to_layer2':
            self.get_init_ws(quiet=quiet)
            self.get_firing_fields(self, filename='placeID_pos.dat', quiet=False)
            self.pre_ids = self.pre_fields.id.values
            self.get_layer2_firing_fields()            
            self.post_ids= self.l2_fields.id.values
            			
        if cell_type == 'layer2_to_layer2':       
            self.get_init_ws(quiet=quiet)
            self.get_layer2_firing_fields()                
            self.pre_ids= self.l2_fields.id.values
            self.post_ids= self.l2_fields.id.values 


        if cell_type == 'layer2_to_layer2_inh':       
            self.get_init_ws(quiet=quiet)
            self.get_layer2_firing_fields(Inh_included=True)                
            self.pre_ids= self.l2_fields.id.values
            self.post_ids= self.l2_inh_fields.id.values 
            print("Inh ids",self.post_ids)


        if cell_type == 'chain':
            self.get_init_ws(quiet=quiet)
            self.get_ids_chain()
            self.get_layer2_firing_fields()  
            self.pre_ids_l2= self.l2_fields.id.values

    def get_ids_chain(self):
           
        self.chain_data = pd.read_csv(os.path.join(self.data_path, 'chain_ids.dat'),
                                   sep='\t')
        
        
        self.pre_ids_unique= np.unique(self.chain_data.iloc[:, 3].to_numpy())
        self.post_ids_unique =np.unique(self.chain_data.iloc[:, 4].to_numpy())


        self.pre_post_pairs = np.column_stack((self.chain_data.iloc[:, 3].to_numpy(), self.chain_data.iloc[:, 4].to_numpy() ))

        # Extract columns 2 and 3 (3rd and 4th columns in 0-based index)
        list_pre_assembly = self.chain_data.iloc[:, 1].to_numpy()
        list_post_assembly = self.chain_data.iloc[:, 2].to_numpy()

        filtered_indices = np.abs(list_post_assembly - list_pre_assembly ) == 1

        self.pre_post_pairs_dist_1 = self.pre_post_pairs[filtered_indices]

        self.pre_centers = self.chain_data.groupby("Seq_Num_pre")["pre"].min().to_numpy()
        self.post_centers = self.chain_data.groupby("Seq_Num_post")["post"].min().to_numpy()
        self.post_ids_per_seq = self.chain_data.groupby("Seq_Num_post")["post"].apply(np.array).to_list()
        self.pre_ids_per_seq = self.chain_data.groupby("Seq_Num_pre")["pre"].apply(np.array).to_list()


        filtered_indices = np.abs(list_post_assembly - list_pre_assembly ) == 2

        self.pre_post_pairs_dist_2 = self.pre_post_pairs[filtered_indices]


        new_elements = np.setdiff1d(self.post_ids_unique, self.pre_ids_unique)
        #print("Elements to be added to self.index:", new_elements)

        # Add these new elements to self.index
        self.pre_ids = np.concatenate((self.pre_ids_unique, new_elements))
        self.pre_ids = np.sort(self.pre_ids)
        self.post_ids = self.pre_ids
        print('pre_ids',self.pre_ids)



    def get_init_ws(self, filename='initial_weights.dat', quiet=False):
        """
        Reads the weight file and writes it into the object.
        """
        if not quiet:
            print('\tWeight: Getting initial weights ...\n')

        self.init_ws = pd.read_csv(os.path.join(self.data_path, filename),
                                   sep='\t')

    def get_action_vecs(self, filename='actionID_dir.dat', quiet=False):
        """
        Reads the action vector file and writes it into the object.
        """
        if not quiet:
            print('\tWeight: Getting action vectors from {} ...\n'.format(filename))

        self.action_vecs = pd.read_csv(os.path.join(self.data_path, filename),
                                       sep='\t')

        self.post_ids = self.action_vecs.id.values
        self.action_dirs = self.action_vecs.to_numpy()[:, 1:].T

    def get_firing_fields(self, filename='placeID_pos.dat', quiet=False):
        """
        Reads the firing field file and writes it into the object.
        """
        if not quiet:
            print('\tWeight: Getting firing fields from {} ...\n'.format(filename))

        self.pre_fields = pd.read_csv(os.path.join(self.data_path, filename),
                                      sep='\t')

        #self.pre_ids = self.pre_fields.id.values
        self.place_locs = self.pre_fields.to_numpy()[:, 1:]

        self.x_range = np.array([0, np.diff(np.unique(self.place_locs[:, 0]))[0]])
        self.y_range = np.array([0, np.diff(np.unique(self.place_locs[:, 1]))[0]])

    def get_layer2_firing_fields(self, Inh_included=False, filename='layer2ID_pos.dat'):
        """
        Reads the place field file and writes it into the object.
        """        
        print('\tWeight: Getting layer2 fields from {} ...\n'.format(filename))

        self.l2_fields = pd.read_csv(os.path.join(self.data_path, filename),
                                      sep='\t')
        
       # self.pre_ids = self.l2_fields.id.values
        
        self.l2_locs = self.l2_fields.to_numpy()[:, 1:]

        self.x2_range = np.array([0, np.diff(np.unique(self.l2_locs[:, 0]))[0]])
        self.y2_range = np.array([0, np.diff(np.unique(self.l2_locs[:, 1]))[0]])

        if Inh_included:
            filename2 = 'layer2_inhID_pos.dat'
            self.l2_inh_fields = pd.read_csv(os.path.join(self.data_path, filename2),
                                      sep='\t')
            self.l2inh_locs = self.l2_inh_fields.to_numpy()[:, 1:]

            self.x2inh_range = np.array([0, np.diff(np.unique(self.l2inh_locs[:, 0]))[0]])
            self.y2inh_range = np.array([0, np.diff(np.unique(self.l2inh_locs[:, 1]))[0]])
            

    def get_border_firing_fields(self, filename='borderID_pos.dat'):
        """
        Reads the place field file and writes it into the object.
        """        
        print('\tWeight: Getting border fields from {} ...\n'.format(filename))

        self.border_fields = pd.read_csv(os.path.join(self.data_path, filename),
                                      sep='\t')

       # self.pre_ids = self.l2_fields.id.values
        
        self.border_locs = self.border_fields.to_numpy()[:, 1:]

        self.xb_range = np.array([0, np.diff(np.unique(self.border_locs[:, 0]))[0]])
        self.yb_range = np.array([0, np.diff(np.unique(self.border_locs[:, 1]))[0]])
            
        
    def vector_border(self, ax, cl = "k", lw_ = 2, ls = 'solid'):
        """
        draws a border around the currently plotted cell population. This
        is useful when plotting grid cells, since their 'borders' will
        be a smaller portion of the environment. When calling this function for
        other populations, the border drawn will likely overlap the environment
        boundaries.
        
        Parameters
        ----------
        ax : Axes
            the matplotlib Axes to draw a border on
        cl : string
            line color option. the default is "k"
        lw_ : int
            line width option. the default is 2
        ls : string
            line style option. the default is 'solid'
        Returns
        -------
        None.
        """
        ax.vlines(self.place_locs[:, 0].min(),
                  self.place_locs[:, 1].min(),
                  self.place_locs[:, 1].max(),
                  color=cl,
                  lw=lw_,
                  linestyle=ls)
        ax.vlines(self.place_locs[:, 0].max(),
                  self.place_locs[:, 1].min(),
                  self.place_locs[:, 1].max(),
                  color=cl,
                  lw=lw_,
                  linestyle=ls)
        ax.hlines(self.place_locs[:, 1].min(),
                  self.place_locs[:, 0].min(),
                  self.place_locs[:, 0].max(),
                  color=cl,
                  lw=lw_,
                  linestyle=ls)
        ax.hlines(self.place_locs[:, 1].max(),
                  self.place_locs[:, 0].min(),
                  self.place_locs[:, 0].max(),
                  color=cl,
                  lw=lw_,
                  linestyle=ls)
        
                
    def delta_w_helper(self, n_t=None, tr_list=None, pop='layer2', frm='pdf', plot_all=True, rotate_dir=None):

        if pop== 'layer2':
            self.read_files(cell_type= pop)
            #self.read_files(cell_type= 'border')
        
        num_explore = int(self.sim_dict['explore']["num_of_explore_phases"])
        #time_begin_forced,time_end_forced,time_begin_explore, time_end_explore, time_begin_rest, time_end_rest = (np.zeros(num_explore) for _ in range(6))
        #param_list = [[0, 0]]
        
        param_list = [[0, 0] for _ in range(len(self.trial_type)+1)]
        type_plot = []
        for i, k in enumerate(self.trial_type):
            param_list[i] = [self.t_inits[i],self.t_inits[i]+self.max_tr_dur[i] ]
            type_plot.append(k)
        param_list[-1] = [self.t_inits[0], self.t_inits[-1]+self.max_tr_dur[-1]]
        type_plot.append("all")
        '''
        for i in range(num_explore):
            
            time_begin_forced[i]= i*( self.sim_dict['Forced']["trials_per_Forced"]*self.sim_dict['Forced']["max_tr_dur"] + self.sim_dict['explore']["trials_per_explore"]*self.sim_dict['explore']["max_tr_dur"] + self.sim_dict['rest']["trials_per_rest"]*self.sim_dict['rest']["max_tr_dur"])
            
            time_end_forced[i] = time_begin_forced[i] + self.sim_dict['Forced']["trials_per_Forced"]*self.sim_dict['Forced']["max_tr_dur"]
            time_begin_rest[i] = time_end_forced[i]
            
            time_end_rest[i] = time_begin_rest[i] + self.sim_dict['rest']["trials_per_rest"]*self.sim_dict['rest']["max_tr_dur"]
            time_begin_explore[i] = time_end_rest[i] 
            time_end_explore[i] = time_begin_explore[i] + self.sim_dict['explore']["trials_per_explore"]*self.sim_dict['explore']["max_tr_dur"]
            param_list[3*i] = [time_begin_forced[i],time_end_forced[i]+1.0]
            
            param_list[3*i+1] = [time_begin_rest[i],time_end_rest[i]+1.0]
            param_list[3*i+2] = [time_begin_explore[i],time_end_explore[i]+1.0]
            
        
        param_list[-1] = [time_begin_forced[0], time_end_rest[-1]]
        '''

        print("param_list_1",param_list)


        fields = []
        times = []
        goal_locs = []
        r_v_sum_list = []
    
        for ind ,pair in enumerate(param_list):
            end_tr_dat = self.tr_params[self.tr_params['trial_num']== self.sim_dict['max_num_trs']] # Takes last goal zone if multiple are used across the trials
            goal_locs.append((end_tr_dat['goal_x'].to_numpy()[0], end_tr_dat['goal_y'].to_numpy()[0]))
            field, time = self.calc_delta_w(pair[0], pair[1],ind, pop=pop)
            print('DONE WITHOUT ERORR')
           # field_border, time = self.calc_delta_w(pair[0], pair[1], pop='border')
            #print (field_border )
           # field = np.concatenate((field, field_border), axis=1)
            #print ( len(field))
            fields.append(field)
            times.append(time)
        
        all_fields, colors = Weight.trim_outliers_zscore(np.hstack(fields))
        all_fields = Weight.normalize_vec(all_fields, self.x2_range, self.y2_range)
        split_fields = np.split(all_fields, len(param_list), axis=1)
        colors = np.split(colors, len(param_list), axis=1)

        for i, field in enumerate(split_fields):
            params = (param_list[i][0], param_list[i][1], times[i][0], times[i][1], colors[i])
            if rotate_dir is not None:
                rotated_field = self.rotate_vec_grid(field, goal_locs[i], rotate_dir)
                r_v_sum_list.append(self.plot_delta_w(params, field,type_plot[i], rotated_field, pref='rotated-'))
            else:
                self.plot_delta_w(params, field,type_plot[i])
        
        if rotate_dir is not None:
            trial_pairs = [str(pair) for pair in param_list]
            df = pd.DataFrame({'trials':trial_pairs, 'vector_sum':r_v_sum_list})
            df.to_csv(os.path.join(self.fig_path, 'rotated_vector_sums.dat'), sep='\t')
            
    def rotate_vec_grid(self, delta_vecs, goal_loc, target_dir=(0,1)):
        zipped = list(zip(delta_vecs[0, :], delta_vecs[1, :]))
        rotated_vecs = np.empty_like(zipped)
        
        for i, vec in enumerate(zipped):
            angle_to_goal = np.arctan2(goal_loc[1] - self.place_locs[i, 1], goal_loc[0] - self.place_locs[i, 0])
            angle = np.arctan2(target_dir[1], target_dir[0]) - angle_to_goal
            
            rotation_matrix = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
            rotated_vecs[i] = np.dot(rotation_matrix, vec)

        x, y = zip(*rotated_vecs)
        
        return np.array([list(x), list(y)])

    
    def plot_delta_w(self, params, field, plot_type, rotated_field=None, pop='layer2', frm='pdf', pref=''):
        """
        Plots a single delta_w plot, using params given by delta_w_helper.
        """
        start, end, start_t, end_t, colors = params  
        rotated_vec_sum = 0 
        
        cmap = ListedColormap(['black', 'red'])
        norm = BoundaryNorm([0, 2, 4], 2)             # Boundary values are arbitrary since each value is set explicitly

        flname = '{}{}_to_action_vectorfield-delta_tr_{}_{}-{}.{}'.format(pref, pop,plot_type, start, end, frm)
        title = fr'$\Delta w \ \text{{in time window:}} \ {start_t/1000:.1f} \text{{ s}} \,-\, {end_t/1000:.1f} \text{{ s}}$'


        if start == end:
            flname = '{}{}_vectorfield-delta_tr{}.{}'.format(pref, pop, start, frm)
            print('\tWeight: Plotting vector field delta for trial {}'.format(start) +
              ' and saving it as {} ...\n'.format(flname))
            title = fr'$ \Delta w _{{tr~{start}}}: {start_t:.2f}s-{end_t:.2f}s$'
        else:
            print('\tWeight: Plotting vector field delta for trials {} - {}'.format(start, end) +
              ' and saving it as {} ...\n'.format(flname))      
        fig, ax = plt.subplots()
        
        print ('colors',colors)

        q = ax.quiver(self.place_locs[:, 0],
                  self.place_locs[:, 1],
                  field[0, :],
                  field[1, :],
                  colors,
                  scale_units='xy',
                  angles='xy',
                  scale=0.5,
                  norm=norm,
                  cmap=cmap)
        if rotated_field is not None:
            qr = ax.quiver(self.place_locs[:, 0],
                      self.place_locs[:, 1],
                      rotated_field[0, :],
                      rotated_field[1, :],
    #                  colors,
                      scale_units='xy',
                      angles='xy',
                      scale=0.5,
    #                  norm=norm,
    #                  cmap=cmap,
                      color='grey'
                      )
            plt.quiverkey(qr, 1.2, .7, .2, 'rotated', color='grey', labelpos='E')
            rotated_vec_sum = np.sum(rotated_field, axis=1)
        ax.set_xlim(self.h_limit)
        ax.set_ylim(self.v_limit)
        ax.set_xlabel('x')
        ax.set_ylabel('y')
        #ax.set_title('Trials {} - {} (t={:.2f}s - {:.2f}s)'.format(start, end, start_t, end_t))
        #ax.set_title(title)
        ax.set_aspect(1)
        # rewrite the environment limits to start from 0
        plt.xticks(ticks=self.h_limit, labels=self.h_label)
        plt.yticks(ticks=self.v_limit, labels=self.v_label)
        plt.quiverkey(q, 1.2, .9, .2, 'real', color='k', labelpos='E')
        plt.quiverkey(q, 1.2, .8, .2, 'trimmed', color='r', labelpos='E')
        
        if not self.hide_goal:
            add_goal_zone(ax, self.sim_dict, tr=1)
            add_starting_point(ax, self.sim_dict, tr=1)
        '''
        if self.env_dict['environment']['obstacles']['flag']:
            add_obstacles(ax, self.env_dict)
        '''
        fig.savefig(os.path.join(self.fig_path, flname), format=frm)
        plt.close(fig)
        
        return rotated_vec_sum
    
    def calc_delta_w(self, start=1, end=None, trial_num=1, pop='layer2'):
        """
        calculates the change in the vector field across trials
        
        Parameters
        ----------
        start : int
            starting trial to calculate
        end : int
            ending trial to calculate
        """
        
        start_t = start
        end_t = end

        print('start_t',start_t)
        print('end_t',end_t)

        if pop == 'layer2' or pop == 'border':
            if start_t == 0 :
                if hasattr(self, 'w_l2_action_init') and self.w_l2_action_init is not None:
                    start_field = self.w_l2_action_init
                else:
                    start_field = self.vector_field(start_t, pop, normalize=False)
                    self.w_l2_action_init = start_field
            else:
                start_field = self.field_temp

            end_field = self.vector_field(end_t,pop, normalize=False)
            delta_field = end_field - start_field
            self.field_temp= end_field 
        
        elif  pop== 'chain':
            start_field = self.weight_matrix_chain(start_t, normalize=False)
            #print(start_field)
            end_field = self.weight_matrix_chain(end_t, normalize=False)
            delta_field = end_field - start_field

        elif pop =='layer2_to_layer2' or pop == 'layer2_to_layer2_inh' : 
            delta_field = self.weight_change_in_layer2(start_t, end_t,trial_num, normalize=False)

        return delta_field, (start_t, end_t)
                

    def vector_field(self, time,pop, normalize=True):
        """
        calculates the vectorfield at the given time for layer 2 to the action neurons

        Parameters
        -data_CHANGE---------
        time : float
            time of the simulation, where the vectorfield is demanded

        Returns
        -------
        weight_field : np.array
            vectorfield

        """
        if pop== 'border':
            w_range = self.w_range_border
        else:
            w_range=self.w_range

        print('\tWeight: Computing weight matrix for vector field ...')
        if time == 0:
            W = self.get_init_weight_matrix(self.init_ws ,pop)
        else:
            if not hasattr(self, 'init_w_mat'):
                self.get_init_weight_matrix(self.init_ws,pop)
            W = self.get_weight_matrix(time,pop)
        W = Weight.normalize(W, w_range)
        weight_field = self.action_dirs.dot(W)
        if normalize:
            weight_field = Weight.normalize_vec(weight_field,
                                                self.x2_range,
                                                self.y2_range)


        return weight_field


    
    def weight_matrix_chain(self, time, normalize=False):
        """
        calculates the vectorfield at the given time for layer 2 to the layer2

        Parameters
        -data_CHANGE---------
        time : float
            time of the simulation, where the vectorfield is demanded

        Returns
        -------
        weight_field : np.array
            vectorfield

        """
        print('\tWeight: Computing weight matrix for vector field ...')
        if time == 0:
            W = self.get_init_weight_matrix(self.init_ws,'layer2')
        else:
            if not hasattr(self, 'init_w_mat'):
                self.get_init_weight_matrix(self.init_ws,'layer2')
            W = self.get_weight_matrix(time,'layer2')
        #W = Weight.normalize(W, self.w_range)
        if normalize:
            W = Weight.normalize_vec(W,
                                                self.x2_range,
                                                self.y2_range)

#        for cell_num, cell in enumerate(self.place_locs):
#            if cell[4] == 2:
#                weight_field[0][cell_num] = 0
#                weight_field[1][cell_num] = 0
        return W


    def weight_change_in_layer2(self, time_start, time_finish,trial_num, normalize=False):


        data_grp = self.data[(self.data.time < time_finish+10.0 )& (self.data.time > time_start -1.0) ].groupby(by=['pre', 'post'])

        if trial_num < self.num_trials-1 :
            data_grp_next_trial = self.data[(self.data.time < time_finish+self.max_tr_dur[trial_num+1] )& (self.data.time > time_finish) ].groupby(by=['pre', 'post'])


        grp_keys = data_grp.groups.keys()
        weight_changes = []
        for i, key in enumerate(grp_keys):
            w_init =  data_grp.get_group(key).weight.values[0]
            
            if trial_num < self.num_trials -1 and key in data_grp_next_trial.groups:
                w_final = data_grp_next_trial.get_group(key).weight.values[0]
            else:
                w_final = data_grp.get_group(key).weight.values[-1]

            change_dict = {
            'pre_id': key[0],          # 'pre' neuron id
            'post_id': key[1],         # 'post' neuron id
            'weight_change': w_final-w_init
            }
        
             # Add the dictionary to the list
            weight_changes.append(change_dict)
        return weight_changes


    def get_update_times(self):
        self.plot_vector_field_placecells()

    def get_weight_matrix(self, T ,pop):
        if pop== 'border':
            Data = self.data_border
            Post_ids = self.post_ids_border
            Pre_ids = self.pre_ids_border
            init_w_mat = self.init_w_mat_border
        else:
            Data = self.data
            Post_ids = self.post_ids
            Pre_ids = self.pre_ids
            init_w_mat = self.init_w_mat

        print('\tWeight: Computing weight matrix for t={}ms\n'.format(T))
        data_grp = Data[Data.time < T].groupby(by=['pre', 'post'])
        grp_keys = data_grp.groups.keys()

        W = copy.deepcopy(init_w_mat)

        for id_pr, pre in enumerate(Pre_ids):
            for id_po, post in enumerate(Post_ids):
                if (pre, post) in grp_keys:
                    W[id_po, id_pr] = data_grp.get_group((pre, post)).weight.values[-1]

        
        #print('weight from the get weight',W)
        #first_column = [row[0] for row in W]
        #print(first_column) 
        return W

    def get_init_weight_matrix(self, W,pop):
        print('\tWeight: Computing weight matrix for t=0 ms\n')

        if pop== 'border':
            Post_ids = self.post_ids_border
            Pre_ids = self.pre_ids_border
        else:
            Post_ids = self.post_ids
            Pre_ids = self.pre_ids

        init_w_mat = np.zeros(shape=(Post_ids.size, Pre_ids.size))
        print('shape init_W' , np.shape(init_w_mat))
        for id_pr, pre in enumerate(Pre_ids):
            mask_pre = W['pre'] == pre
           # print(mask_pre)
            for id_po, post in enumerate(Post_ids):
                mask_post = W['post'] == post
                mask = mask_post & mask_pre
                try:
                    init_w_mat[id_po, id_pr] = W.loc[mask, 'weight'].values[0]
                    #print(f'Weight from pre{id_pr} to post{id_po} is {self.init_w_mat[id_po, id_pr]}')
                except IndexError:
                    init_w_mat[id_po, id_pr]=0
                   # print(f'!!!!!!!!!!!!!!!! ValueError: post:{post} pre:{pre}')
                    exit
        #print('initial weights',self.init_w_mat )
        #first_column = [row[0] for row in self.init_w_mat]
        #print(first_column) 

        if pop== 'border':
            self.init_w_mat_border = init_w_mat  
        else:
            self.init_w_mat= init_w_mat  

        return init_w_mat

   
    def get_data_smth(self, bins):
        self.data_smth = self.data.copy(deep=True)

        bins = np.append(bins, [2*bins[-1]- bins[-2]])
        bin_labels = bins[:-1]

        self.data_smth['time_bin'] = pd.cut(self.data_smth['time'], bins=bins, labels=bin_labels, right=False)   
        summed_weights = self.data_smth.groupby(['post', 'time_bin'], observed=False)['weight'].mean().reset_index()
        pivoted = summed_weights.pivot(index='post', columns='time_bin', values='weight')
        self.data_smth = pivoted.fillna(0).values

    
    def get_data_range(self, bins):
        self.vmin = np.inf
        self.vmax = 0

        for bin in bins:
            data_smth = self.data.copy(deep=True)

            bin = np.append(bin, [2*bin[-1]- bin[-2]])
            bin_labels = bin[:-1]

            data_smth['time_bin'] = pd.cut(data_smth['time'], bins=bin, labels=bin_labels, right=False)   
            summed_weights = data_smth.groupby(['post', 'time_bin'], observed=False)['weight'].mean().reset_index()
            pivoted = summed_weights.pivot(index='post', columns='time_bin', values='weight')
            data_smth = pivoted.fillna(0).values

            if np.min(data_smth) < self.vmin:
                self.vmin = np.min(data_smth)
            
            if np.max(data_smth) > self.vmax:
                self.vmax = np.max(data_smth)


    def create_weighted_graph_with_matrix(self,weight_matrix, edges='all_to_all'):
        G = nx.DiGraph()
        
        self.index = self.pre_ids - np.min(self.pre_ids_l2)
        min_index = np.min(self.pre_ids)

        x= self.l2_locs[:, 0]
        y= self.l2_locs[:, 1]
        
   
        for node in self.index:
            G.add_node(node, pos=np.array([15.0* x[node] , 15.0* y[node]]))

        first_column = [row[0] for row in weight_matrix]
 
       
        if edges == 'all_to_all' :
            for i, source in enumerate(G.nodes()):
                for j, target in enumerate(G.nodes()):
                    if i != j and weight_matrix[j][i] != 0:
                        weight = round ( weight_matrix[j][i],2)
                        if weight != 0.0 :
                            G.add_edge(source, target, weight=round(weight,2))

        elif edges == 'just_chain' :
            graph_nodes = list(G.nodes())
           
            for row in self.pre_post_pairs:
                i = np.where(self.pre_ids == row[0])[0]
                j = np.where(self.pre_ids == row[1])[0]
                weight = round ( weight_matrix[j[0]][i[0]],2)  
                G.add_edge(graph_nodes[i[0]], graph_nodes[j[0]], weight=round(weight,2)) 
                #print(weight)      
        elif edges == '1_dist_chain':
            graph_nodes = list(G.nodes())

            for row in self.pre_post_pairs_dist_1:
                i = np.where(self.pre_ids == row[0])[0]
                j = np.where(self.pre_ids == row[1])[0]
                
                weight = round ( weight_matrix[j[0]][i[0]],2)  
                G.add_edge(graph_nodes[i[0]], graph_nodes[j[0]], weight=round(weight,2))  

        elif edges == '2_dist_chain':
            graph_nodes = list(G.nodes())

            for row in self.pre_post_pairs_dist_2:
                i = np.where(self.pre_ids == row[0])[0]
                j = np.where(self.pre_ids == row[1])[0]
                
                weight = round ( weight_matrix[j[0]][i[0]],2)  
                G.add_edge(graph_nodes[i[0]], graph_nodes[j[0]], weight=round(weight,2))  

        elif edges == 'average_1_dist':
            graph_nodes = list(G.nodes())
            for ind_pre , pre_center in enumerate(self.pre_centers):
                i_center = np.where(self.pre_ids == pre_center)[0]
                j_center = np.where(self.pre_ids == self.post_centers[ind_pre])[0]
                
                post_ids=self.post_ids_per_seq[ind_pre]
                pre_ids = self.pre_ids_per_seq[ind_pre]
                weight_av= 0.0 
                num_weights = 0

                for pre_id in pre_ids:
                    for post_id in post_ids:
                        i = np.where(self.pre_ids == pre_id)[0]
                        j = np.where(self.pre_ids == post_id)[0]
                        weight = round ( weight_matrix[j[0]][i[0]],2)  
                        weight_av += weight
                        num_weights += 1
                weight_av /= num_weights

                G.add_edge(graph_nodes[i_center[0]], graph_nodes[j_center[0]], weight=round(weight_av,2))  
        return G


    def create_weighted_graph_with_weight_dict(self,weight_dict, edges='all_to_all'):
        
        G = nx.DiGraph()
        

        layer2_changed_pre_ids = [item['pre_id'] for item in weight_dict]
        layer2_changed_post_ids = [item['post_id'] for item in weight_dict]
        delta_w= [item['weight_change'] for item in weight_dict]

        self.index = self.pre_ids - np.min(self.pre_ids)
        x= self.l2_locs[:, 0]
        y= self.l2_locs[:, 1]
        
        for node in self.index:
            G.add_node(node, pos=np.array([15.0* x[node] , 15.0* y[node]]))

        for index , pre_id in enumerate(layer2_changed_pre_ids):
            graph_nodes = list(G.nodes())
            ind_pre = pre_id - np.min(self.pre_ids)
            ind_post = layer2_changed_post_ids[index]-np.min(self.pre_ids)
            G.add_edge(graph_nodes[ind_pre], graph_nodes[ind_post], weight=round(delta_w[index],2)) 
        return G
   
    def Creat_Plot_layer2_vector_field(self, weight_dict, time,cell_type, phase='explore1', fl_suffix='', frm='pdf'):
        # Extract the pre_ids, post_ids, and delta_w
        
        
        layer2_changed_pre_ids = [item['pre_id'] for item in weight_dict]
        layer2_changed_post_ids = [item['post_id'] for item in weight_dict]
        delta_w = [item['weight_change'] for item in weight_dict]

        self.index = self.pre_ids - np.min(self.pre_ids)
        x = self.l2_locs[:, 0]
        y = self.l2_locs[:, 1]

        if cell_type == 'layer2_to_layer2_inh':
            self.index_inh = self.post_ids - np.min(self.post_ids)
            x_inh = self.l2inh_locs[:, 0]
            y_inh = self.l2inh_locs[:, 1]


        # Create a defaultdict to group post_ids and delta_w by pre_id
        pre_id_dict = defaultdict(list)

        # Iterate through the items and group them by pre_id
        for pre_id, post_id, delta in zip(layer2_changed_pre_ids, layer2_changed_post_ids, delta_w):
            pre_id_dict[pre_id].append((post_id, delta))

        # Variables to store the data for plotting
        unique_pre_ids = []
        dot_product_x_list = []
        dot_product_y_list = []
        magnitude_list = []
        xs_pre = []
        ys_pre = []
        average_weight_change =[]
        max_weight_change =[]
        min_weight_change = []
        for pre_id, values in pre_id_dict.items():
            post_ids = [v[0] for v in values]
            deltas = [v[1] for v in values]
            
            average_weight_change.append(np.mean(deltas))
            max_weight_change.append(np.max(deltas))
            min_weight_change.append(np.min(deltas))

            # Get pre and post locations
            x_pre = x[pre_id - np.min(self.pre_ids)]
            y_pre = y[pre_id - np.min(self.pre_ids)]

            if cell_type == 'layer2_to_layer2' :
                x_posts = [x[post_id - np.min(self.pre_ids)] for post_id in post_ids]
                y_posts = [y[post_id - np.min(self.pre_ids)] for post_id in post_ids]
            elif cell_type == 'layer2_to_layer2_inh':
                x_posts = [x_inh[post_id - np.min(self.post_ids)] for post_id in post_ids]
                y_posts = [y_inh[post_id - np.min(self.post_ids)] for post_id in post_ids]



            # Calculate the difference for x and y (vector from pre to post)
            x_diff = np.array(x_posts) - x_pre
            y_diff = np.array(y_posts) - y_pre
            magnitude = np.sqrt(x_diff**2 + y_diff**2)

            # Normalize the difference to get unit vectors (direction only)
            non_zero_magnitude = magnitude != 0  # Avoid division by zero
            x_diff[non_zero_magnitude] /= magnitude[non_zero_magnitude]
            y_diff[non_zero_magnitude] /= magnitude[non_zero_magnitude]

            # Calculate the dot product of x_diff and deltas
            dot_product_x = np.dot(x_diff, deltas)
            dot_product_y = np.dot(y_diff, deltas)
            
            vector_magnitude = np.sqrt(dot_product_x**2 + dot_product_y**2)
            magnitude_list.append(vector_magnitude)

            # Append dot product results to the lists
            '''
            if vector_magnitude != 0 :
                dot_product_x_list.append(dot_product_x/vector_magnitude )
                dot_product_y_list.append(dot_product_y/vector_magnitude )
            else:
                dot_product_x_list.append(dot_product_x)
                dot_product_y_list.append(dot_product_y)
            '''
            dot_product_x_list.append(dot_product_x)
            dot_product_y_list.append(dot_product_y)    
            # Store pre positions for plotting
            xs_pre.append(x_pre)
            ys_pre.append(y_pre)

        # Convert lists to arrays
        xs_pre_array = np.array(xs_pre)
        ys_pre_array = np.array(ys_pre)

        dot_product_x_array = np.array(dot_product_x_list)
        dot_product_y_array = np.array(dot_product_y_list)
        magnitude_array = np.array(magnitude_list)


        non_zero_magnitude = magnitude_array != 0
        dot_product_x_array[non_zero_magnitude] /= magnitude_array[non_zero_magnitude]  # Normalize the x components
        dot_product_y_array[non_zero_magnitude] /= magnitude_array[non_zero_magnitude]  # Normalize the y components


        # Normalize magnitude for color coding
        cmap1 = plt.cm.plasma  # You can choose a different color map
        norm1 = Normalize(vmin=magnitude_array.min(), vmax=magnitude_array.max())  # Normalize the color scale

        # Create the plot
        flname = f'{phase}_{cell_type}_vectorfield-delta_{time}ms.{frm}'
        title = fr'$ Recurrent \Delta w_{{{time}}}\ s$'

        fig, ax = plt.subplots()
        q = ax.quiver(xs_pre_array, ys_pre_array, dot_product_x_array, dot_product_y_array, magnitude_array,
                    scale_units='width', angles='xy', scale=20.0, cmap=cmap1, 
                    norm=norm1, width=0.001)

        # Add color bar to show magnitude
        cbar = fig.colorbar(q, ax=ax)
        cbar.set_label(r'$\Delta W$', fontsize=12)

        # Set plot limits and labels
        ax.set_xlim(self.h_limit)
        ax.set_ylim(self.v_limit)
        ax.set_xlabel('x')
        ax.set_ylabel('y')
        ax.set_title(title)
        ax.set_aspect(1)
        plt.xticks(ticks=self.h_limit, labels=self.h_label)
        plt.yticks(ticks=self.v_limit, labels=self.v_label)

        # Add goal zone and starting point if required
        add_goal_zone(ax, self.sim_dict, tr=1)
        add_starting_point(ax, self.sim_dict, tr=1)

        # Save the plot
        fig.savefig(os.path.join(self.fig_path, flname), format=frm)
        plt.close(fig)




        ######################plot the average weight change


                # Normalize average weight change for color coding
        cmap2 = plt.cm.viridis  # You can choose a different color map
        #norm2 = Normalize(vmin=min(average_weight_change), vmax=max(average_weight_change))  # Normalize color scale

        # Create scatter plot for average weight change
        fig2, ax2 = plt.subplots()
        sc = ax2.scatter(xs_pre_array, ys_pre_array, c=average_weight_change, cmap=cmap2, s=50)

        # Add color bar to indicate average weight change
        cbar2 = fig2.colorbar(sc, ax=ax2)
        cbar2.set_label(r'Average $\Delta W$', fontsize=12)

        # Set plot limits and labels
        ax2.set_xlim(self.h_limit)
        ax2.set_ylim(self.v_limit)
        ax2.set_xlabel('x')
        ax2.set_ylabel('y')
        ax2.set_title(fr'$ Average \Delta w_{{{time}}}\ s$')
        ax2.set_aspect(1)
        plt.xticks(ticks=self.h_limit, labels=self.h_label)
        plt.yticks(ticks=self.v_limit, labels=self.v_label)

        # Add goal zone and starting point if required
        add_goal_zone(ax2, self.sim_dict, tr=1)
        add_starting_point(ax2, self.sim_dict, tr=1)

        # Save the plot
        flname2 = f'{phase}_{cell_type}_avg_weight_change_{time}ms.{frm}'
        fig2.savefig(os.path.join(self.fig_path, flname2), format=frm)
        plt.close(fig2)






        ######################plot the average weight change


                # Normalize average weight change for color coding
        cmap3 = plt.cm.viridis  # You can choose a different color map
        #norm2 = Normalize(vmin=min(average_weight_change), vmax=max(average_weight_change))  # Normalize color scale

        # Create scatter plot for average weight change
        fig3, ax3 = plt.subplots()
        sc = ax3.scatter(xs_pre_array, ys_pre_array, c=max_weight_change, cmap=cmap2, s=50)

        # Add color bar to indicate average weight change
        cbar3 = fig3.colorbar(sc, ax=ax3)
        cbar3.set_label(r'Average $\Delta W$', fontsize=12)

        # Set plot limits and labels
        ax3.set_xlim(self.h_limit)
        ax3.set_ylim(self.v_limit)
        ax3.set_xlabel('x')
        ax3.set_ylabel('y')
        ax3.set_title(fr'$ Max \Delta w_{{{time}}}\ s$')
        ax3.set_aspect(1)
        plt.xticks(ticks=self.h_limit, labels=self.h_label)
        plt.yticks(ticks=self.v_limit, labels=self.v_label)

        # Add goal zone and starting point if required
        add_goal_zone(ax3, self.sim_dict, tr=1)
        add_starting_point(ax3, self.sim_dict, tr=1)

        # Save the plot
        flname3 = f'{phase}_{cell_type}_Max_weight_change_{time}ms.{frm}'
        fig3.savefig(os.path.join(self.fig_path, flname3), format=frm)
        plt.close(fig3)






        ######################plot the MA weight change


                # Normalize average weight change for color coding
        cmap4 = plt.cm.viridis  # You can choose a different color map
        #norm2 = Normalize(vmin=min(average_weight_change), vmax=max(average_weight_change))  # Normalize color scale

        # Create scatter plot for average weight change
        fig4, ax4 = plt.subplots()
        sc = ax4.scatter(xs_pre_array, ys_pre_array, c=min_weight_change, cmap=cmap2, s=50)

        # Add color bar to indicate average weight change
        cbar4 = fig4.colorbar(sc, ax=ax4)
        cbar4.set_label(r'Average $\Delta W$', fontsize=12)

        # Set plot limits and labels
        ax4.set_xlim(self.h_limit)
        ax4.set_ylim(self.v_limit)
        ax4.set_xlabel('x')
        ax4.set_ylabel('y')
        ax4.set_title(fr'$ Min \Delta w_{{{time}}}\ s$')
        ax4.set_aspect(1)
        plt.xticks(ticks=self.h_limit, labels=self.h_label)
        plt.yticks(ticks=self.v_limit, labels=self.v_label)

        # Add goal zone and starting point if required
        add_goal_zone(ax4, self.sim_dict, tr=1)
        add_starting_point(ax4, self.sim_dict, tr=1)

        # Save the plot
        flname4 = f'{phase}_{cell_type}_Min_weight_change_{time}ms.{frm}'
        fig4.savefig(os.path.join(self.fig_path, flname4), format=frm)
        plt.close(fig4)

    def plot_weight_graph_layer2(self,cell_type='chain', plot_type='vector', fl_suffix='', frm='pdf'):
        """
        plots the weight Graph , in read files , layer2_to_layer2 or place_to_layer2

        """
        '''
        if cell_type == 'layer2_to_layer2':
            self.get_times_from_DA(dop_flname='dopamine_l2-0.gdf')

            #if connection type is STDP then self.times should be manualy sellected
        elif cell_type == 'place_to_layer2':
            self.get_times_from_DA(dop_flname='dopamine_p-0.gdf') 
        '''

        self.read_files(cell_type= cell_type)
        num_explore = int(self.sim_dict['explore']["num_of_explore_phases"])
        time_begin_forced,time_end_forced,time_begin_explore, time_end_explore, time_begin_rest, time_end_rest = (np.zeros(num_explore) for _ in range(6))
        
     
        for i, tr_type in enumerate(self.trial_type):
   
            field, time = self.calc_delta_w(self.t_inits[i],self.t_inits[i]+self.max_tr_dur[i] ,i, pop=cell_type)
            
            if cell_type == 'chain':
                self.chain_plot_helper(field,time,cell_type, '{}_{}'.format(tr_type,i+1), fl_suffix='', frm='pdf',edges='just_chain')
               # self.chain_plot_helper(field,time,cell_type,'{}_{}'.format(tr_type,i+1),fl_suffix='', frm='pdf',edges='all_to_all')
                self.chain_plot_helper(field,time,cell_type,'{}_{}'.format(tr_type,i+1), fl_suffix='', frm='pdf',edges='1_dist_chain')
                self.chain_plot_helper(field,time,cell_type,'{}_{}'.format(tr_type,i+1), fl_suffix='', frm='pdf',edges='average_1_dist')
                #self.chain_plot_helper(field,time,cell_type,'explore{}'.format(i+1),fl_suffix='', frm='pdf',edges='2_dist_chain')
            elif (cell_type == 'layer2_to_layer2' or cell_type == 'layer2_to_layer2_inh')  and plot_type == 'all':
                self.chain_plot_helper(field,time,cell_type,'{}_{}'.format(tr_type,i+1), fl_suffix='', frm='pdf')
            elif (cell_type == 'layer2_to_layer2' or cell_type == 'layer2_to_layer2_inh') and plot_type == 'vector':
            	self.Creat_Plot_layer2_vector_field(field,time,cell_type,'{}_{}'.format(tr_type,i+1), fl_suffix='', frm='pdf')

        for k in range (int(self.sim_dict['Forced']["num_of_Forced_phases"])):
            Forced_total_dur = self.sim_dict['Forced']["trials_per_Forced"] * self.sim_dict['Forced']["max_tr_dur"]
            rest_dur = self.sim_dict['rest']["trials_per_rest"] * self.sim_dict['rest']["max_tr_dur"]
            start_forced = k * (Forced_total_dur +rest_dur)
            end_forced = start_forced + Forced_total_dur
            trial_num_last_forced = int(k*(self.sim_dict['Forced']["trials_per_Forced"]+ self.sim_dict['rest']["trials_per_rest"] ) + self.sim_dict['Forced']["trials_per_Forced"])
            field, time = self.calc_delta_w(start_forced,end_forced,trial_num_last_forced, pop=cell_type)
            self.Creat_Plot_layer2_vector_field(field,time,cell_type,'{}_{}'.format("Total_Forced",k+1), fl_suffix='', frm='pdf')

        for k in range (int(self.sim_dict['explore']["num_of_explore_phases"])):
            Forced_total_dur = self.sim_dict['explore']["trials_per_explore"] * self.sim_dict['explore']["max_tr_dur"]
            rest_dur = self.sim_dict['rest']["trials_per_rest"] * self.sim_dict['rest']["max_tr_dur"]
            start_forced = k * (Forced_total_dur +rest_dur)
            end_forced = start_forced + Forced_total_dur
            trial_num_last_forced = int(k*(self.sim_dict['explore']["trials_per_explore"]+ self.sim_dict['rest']["trials_per_rest"] ) + self.sim_dict['explore']["trials_per_explore"])
            field, time = self.calc_delta_w(start_forced,end_forced,trial_num_last_forced, pop=cell_type)
            self.Creat_Plot_layer2_vector_field(field,time,cell_type,'{}_{}'.format("Total_explore",k+1), fl_suffix='', frm='pdf')


        # and the total change:
        if (cell_type == 'layer2_to_layer2' or cell_type == 'layer2_to_layer2_inh') and plot_type == 'vector':
            field, time = self.calc_delta_w(self.t_inits[0],self.t_inits[-1]+self.max_tr_dur[-1] ,self.num_trials, pop=cell_type)
            self.Creat_Plot_layer2_vector_field(field,time,cell_type,'Total', fl_suffix='', frm='pdf')
        '''    
        self.chain_plot_helper(field,time,cell_type,'Total', fl_suffix='', frm='pdf',edges='just_chain')
        self.chain_plot_helper(field,time,cell_type,'Total',fl_suffix='', frm='pdf',edges='all_to_all')
        self.chain_plot_helper(field,time,cell_type,'Total', fl_suffix='', frm='pdf',edges='1_dist_chain')
        self.chain_plot_helper(field,time,cell_type,'Total',fl_suffix='', frm='pdf',edges='2_dist_chain')
        '''

    def chain_plot_helper(self,field,time,cell_type,phase='explore1',fl_suffix='', frm='pdf',edges='just_chain'):
        flname = '{}layer2_Graph_change_in-{:.0f}ms_till_{:.0f}ms-{}.{}'.format(edges,time[0],time[1], fl_suffix, frm)
        print('\tWeight: Plotting weight graph for time {}'.format(time[0]) +
                    ' and saving it as {} ...\n'.format(flname))   

        if cell_type == 'chain':
            Graph = self.create_weighted_graph_with_matrix(field,edges)   
        elif cell_type == 'layer2_to_layer2':
            Graph = self.create_weighted_graph_with_weight_dict(field,edges)
        
        

        fig, ax = plt.subplots()

        '''    
        pos = nx.get_node_attributes(Graph, 'pos')
        nx.draw(Graph, pos, with_labels=True, node_size=700, node_color='skyblue', font_size=5, font_color='black', font_weight='bold', arrowsize=10)
        labels = nx.get_edge_attributes(Graph, 'weight')
        nx.draw_networkx_edge_labels(Graph, pos, edge_labels=labels)
        plt.show()            
        '''

                    # Get positions of nodes
        pos = nx.get_node_attributes(Graph, 'pos')

        # Get edge weights
        weights = nx.get_edge_attributes(Graph, 'weight').values()
        #print(weights)
        

        '''

                    # Normalize weights for colormap
        norm = mcolors.Normalize(vmin=min(weights), vmax=max(weights))

            # Choose a colormap
        cmap = plt.cm.viridis

        # Draw the graph
        nx.draw(Graph, pos, with_labels=True, node_size=50, node_color='skyblue', font_size=1, font_color='black', font_weight='bold', arrowsize=2)

        # Draw edges with color mapping based on weights
        edges = Graph.edges(data=True)

        edge_colors = [cmap(norm(data['weight'])) for _, _, data in edges]
        nx.draw_networkx_edges(Graph, pos, edge_color=edge_colors, width=0.5)


        # Create a colorbar
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])
        plt.colorbar(sm, label='Edge Weight')
        '''

        # Normalize weights for colormap
        norm = mcolors.Normalize(vmin=min(weights), vmax=max(weights))

        # Choose a diverging colormap
        cmap = plt.cm.coolwarm
        
        nx.draw(Graph, pos, with_labels=False, node_size=5, node_color='skyblue', font_size=1, font_color='black', font_weight='bold', arrowsize=2)
        
        # Draw edges with color mapping based on weights
        edges = Graph.edges(data=True)
        edge_colors = [cmap(norm(data['weight'])) for _, _, data in edges]
        nx.draw_networkx_edges(Graph, pos, edge_color=edge_colors, width=0.5)
        
        # Create a colorbar
        fig, ax = plt.gcf(), plt.gca()
        cbar = fig.colorbar(plt.cm.ScalarMappable(cmap=cmap, norm=norm), ax=ax)
        cbar.set_label(r'$\Delta W$', fontsize=12)
         # Show the plot
        
        ax.set_xlabel('x (a.u.)')
        ax.set_ylabel('y (a.u.)')
        ax.set_title('t = {} ms'.format(time))
        ax.set_aspect(1)
        # rewrite the environment limits to start from 0
        plt.xticks(ticks=self.h_limit, labels=self.h_label)
        plt.yticks(ticks=self.v_limit, labels=self.v_label)
        #plt.show()

        fig.savefig(os.path.join(self.fig_path, flname), format=frm)
        plt.close(fig)





        # detect outliers using the Z-score
    @staticmethod
    def trim_outliers_zscore(data, threshold=3):
        
        transform = data.copy().T
        magnitudes = np.linalg.norm(transform, axis=1)
        z_scores = stats.zscore(magnitudes)
        indices = np.nonzero(np.abs(z_scores) > threshold)
        
        non_outliers = magnitudes[np.where(np.abs(z_scores) <= threshold)]
        scaling_factor = np.max(non_outliers)

        # Scale down the outlier vectors while preserving direction
        transform[indices] *= scaling_factor / magnitudes[indices][:, np.newaxis]
        
        # Add color information (integer values are arbitrary, as long as they are different)
        #colors = np.full_like(transform[:,0], 1.0, dtype=float).reshape(-1, 1)
          # Set color to black (represented as 0 for all points)
        colors = np.full_like(transform[:,0], 0.0, dtype=float).reshape(-1, 1)
        #np.put(colors, indices, 3.0)
#        transform = np.hstack((transform, colors))
        
        return transform.T, colors.T
    

    @staticmethod
    def normalize(var, var_range):
        min_ = var_range[0]
        max_ = var_range[1]
        return (var - min_) / (max_ - min_)

    @staticmethod
    def normalize_vec(var, rangex, rangey):
        var = var / var.max()
        min_ = rangex[0]
        max_ = rangex[1]
        var[0, :] = var[0, :] * (max_ - min_)
        min_ = rangey[0]
        max_ = rangey[1]
        var[1, :] = var[1, :] * (max_ - min_)
        return var
    def normalize_vec_2(var, range_env):
        var = var / var.max()
        min_ = range_env[0]
        max_ = range_env[1]
        var = var * (max_ - min_)
        return var





    def plot_vector_field(self, fl_suffix='', frm='pdf', cell_type='layer2', border_flag=False, show_obs=False):
        """
        plots the vector feedforward weight of each cell of the desired type 
        and represents an arrow at the topological position of that cell

        Parameters
        ----------
        fl_suffix : string
            suffix to append to saved file name. The default is ''.
        frm : string 
            format of the saved file. The default is 'pdf'.
        cell_type : string
            The population to draw a vector field for. The default is 'place'.
        border_flag : bool
            Option determining whether or not a border should be drawn around the vector field.
            This may not be the same borders as those defined by the environment boundaries- see vector_border()
        show_obs : bool
            Option determining whether or not to draw vectors for obstacle cells.
        Returns
        -------
        None.

        """
        self.read_files(cell_type= cell_type)
        scale = 0
        #if cell_type == 'place':
         #   self.get_times_from_DA(dop_flname='dopamine_p-0.gdf')
          #  scale = .5
        if cell_type == 'layer2':
            self.get_times_from_DA(dop_flname='dopamine_l2-0.gdf')
            scale = .5       
        elif cell_type == 'grid':
            self.get_times_from_DA(dop_flname='dopamine_g-0.gdf')
            scale = .5
        elif cell_type == 'border':
            self.get_times_from_DA(dop_flname='dopamine_b-0.gdf')
            self.get_init_ws()
            self.get_action_vecs()
            self.get_firing_fields(filename='borderID_pos.dat')
            self.w_range = [0, 1]
            self.times = [0]
            scale = 1.8
        else:
            raise ValueError('cell_type must be provided to plot_vector_field')
        for time in self.times:
            flname = 'vectorfield-weight_{}-{:.0f}ms-{}.{}'.format(cell_type[0], time, fl_suffix, frm)
            print('\tWeight: Plotting vector field for time {}'.format(time) +
                  ' and saving it as {} ...\n'.format(flname))
            fig, ax = plt.subplots()
            vector_field = self.vector_field(time)
            ax.quiver(self.place_locs[:, 0],
                      self.place_locs[:, 1],
                      vector_field[0, :],
                      vector_field[1, :],
                      scale_units='xy',
                      angles='xy',
                      scale=scale)
            ax.set_xlim(self.h_limit)
            ax.set_ylim(self.v_limit)
            ax.set_xlabel('x')
            ax.set_ylabel('y')
            ax.set_title('t = {} ms'.format(time))
            ax.set_aspect(1)
            # rewrite the environment limits to start from 0
            plt.xticks(ticks=self.h_limit, labels=self.h_label)
            plt.yticks(ticks=self.v_limit, labels=self.v_label)
            '''
            if cell_type == 'border' and show_obs:
                if self.sim_dict['environment']['obstacles']['flag']:
                    self.get_firing_fields(filename='obstacleID_pos.dat')
                    vector_field = self.vector_field(time)
                    ax.quiver(self.place_locs[:, 0],
                    self.place_locs[:, 1],
                    vector_field[0, :],
                    vector_field[1, :],
                    scale_units='xy',
                    angles='xy',
                    scale=1.8)
            '''
            if not self.hide_goal:
                tr = self.get_trial_from_t(time)
                if tr <= self.sim_dict['max_num_trs']: 
                    add_goal_zone(ax, self.sim_dict, tr=tr)
                else:
                    print(f'Warning: found dopamine spikes after {self.sim_dict["max_num_trs"]} trials concluded')
            
            if border_flag:
                self.vector_border(ax, ls='dotted')
            fig.savefig(os.path.join(self.fig_path, flname), format=frm)
            plt.close(fig)

    def vector_grid(self, vector_field, cell_num, rep_type):
        """
        calculates the vectorfield of one grid location in the environment.
        'grid location' in this context indicates the grid of starting 
        positions for vectors being drawn in the environment, and is not 
        specifically associated with grid cells!

        Parameters
        ----------
        vector_field : TYPE
            DESCRIPTION.
        cell_num : 
            number of the cell
        rep_type : float or int
            DESCRIPTION place=0, grid=1, border=2

        Returns
        -------
        None.

        """
        for j in [2, 3]:
            for k in range(self.temp_vec_field.shape[1]):
                self.temp_vec_field[j, k] = vector_field[j - 2, cell_num]
        max_fr = self.place_locs[cell_num, 5]
        if self.place_locs[cell_num, 4] == 0:  # place
            for j in range(self.temp_vec_field.shape[1]):
                d_x = ((self.temp_vec_field[0, j] - self.place_locs[cell_num, 0]) / self.place_locs[cell_num, 2]) ** 2
                d_y = ((self.temp_vec_field[1, j] - self.place_locs[cell_num, 1]) / self.place_locs[cell_num, 3]) ** 2
                self.temp_vec_field[2, j] = max_fr * self.temp_vec_field[2, j] * np.exp(-(d_x + d_y) / 2)
                self.temp_vec_field[3, j] = max_fr * self.temp_vec_field[3, j] * np.exp(-(d_x + d_y) / 2)
        elif self.place_locs[cell_num, 4] == 1:  # grid
            i_ = np.arange(0, 3)
            for j in range(self.temp_vec_field.shape[1]):
                omega = 2 * np.pi / (np.sin(np.pi / 3) * self.place_locs[cell_num, 2])
                phil = -np.pi / 6 + i_ * np.pi / 3
                kl = np.array([np.cos(phil), np.sin(phil)]).T
                S = max_fr * np.exp(self.place_locs[cell_num, 3] * (np.sum(
                    np.cos(omega * np.dot(kl, self.temp_vec_field[0:2, j] - self.place_locs[cell_num, 0:2]))) - 3) / 3)
                self.temp_vec_field[2, j] = self.temp_vec_field[2, j] * S
                self.temp_vec_field[3, j] = self.temp_vec_field[3, j] * S
        elif self.place_locs[cell_num, 4] == 2:  # border
            for j in range(self.temp_vec_field.shape[1]):
                if self.place_locs[cell_num, 0] - self.place_locs[cell_num, 2] <= self.temp_vec_field[0, j] and \
                        self.temp_vec_field[0, j] <= self.place_locs[cell_num, 0] + self.place_locs[cell_num, 2]:
                    if self.place_locs[cell_num, 1] - self.place_locs[cell_num, 3] <= self.temp_vec_field[1, j] and \
                            self.temp_vec_field[1, j] <= self.place_locs[cell_num, 1] + self.place_locs[cell_num, 3]:
                        self.temp_vec_field[2, j] = self.temp_vec_field[2, j] * max_fr
                        self.temp_vec_field[3, j] = self.temp_vec_field[3, j] * max_fr
                else:
                    self.temp_vec_field[2, j] = 0
                    self.temp_vec_field[3, j] = 0
        else:
            print("Representation unknown! Check the create_grid_positions.py")

    def plot_vector_field_stack(self, fl_suffix='', frm='pdf', plot_ind=True, cell_type=None):
        '''
        sums up the individual vector fields

        Parameters
        ----------
        fl_suffix : TYPE, optional
            Suffix to append to plot filenames. The default is ''.
        frm : TYPE, optional
            formats for saved plots. The default is 'pdf'.
        plot_ind : bool
            indicates if individual vectorfields should be saved
        cell_type: string
            indicates which cell population to plot an averaged vector field for.

        Returns
        -------
        None.

        '''
        if cell_type == 'place':
            self.get_times_from_DA(dop_flname='dopamine_p-0.gdf')
        elif cell_type == 'layer2':
            self.get_times_from_DA(dop_flname='dopamine_l2-0.gdf')    
        elif cell_type == 'grid':
            self.get_times_from_DA(dop_flname='dopamine_g-0.gdf')
        elif cell_type == 'border':
            self.get_times_from_DA(dop_flname='dopamine_b-0.gdf')
            self.get_init_ws()
            self.get_action_vecs()
            self.get_firing_fields(filename='borderID_pos.dat')
            self.w_range = [0, 1]
            self.times = [0]
        else:
            raise ValueError('cell_type must be provided to plot_vector_field_stack')
        self.x_vect_pos = np.linspace(-1.2, 1.2, 16)
        self.y_vect_pos = np.linspace(-1.2, 1.2, 16)
        self.temp_vec_field = np.zeros([4, self.x_vect_pos.shape[0] * self.y_vect_pos.shape[0]])
        n = 0
        for j in range(self.x_vect_pos.shape[0]):
            for k in range(self.y_vect_pos.shape[0]):
                self.temp_vec_field[0, n] = self.x_vect_pos[j]
                self.temp_vec_field[1, n] = self.y_vect_pos[k]
                n += 1

        for time in self.times:
            self.stack_vec_field = np.zeros([2, self.x_vect_pos.shape[0] * self.y_vect_pos.shape[0]])
            path = os.path.join(self.fig_path, "VectorField_" + str(int(time)) + "ms")
            if not os.path.exists(path):
                os.system("mkdir " + path)
            vector_field = self.vector_field(time)
            for i in range(len(vector_field[0, :])):
                flname = '{}_vectorfield-weight-{:.0f}ms-{}{}.{}'.format(cell_type, time, fl_suffix, str(i), frm)
                self.vector_grid(vector_field, i, self.place_locs[i, 4])
                if self.place_locs[i, 4] != 2:
                    self.stack_vec_field = self.stack_vec_field + self.temp_vec_field[2:4, :]
                if plot_ind:
                    print('\tWeight: Plotting vector field for time {}'.format(time) +
                          ' and saving it as {} ...\n'.format(flname))
                    clr = ['b', 'orange', 'g']

                    scl = self.place_locs[i, 5]
                    fig, ax = plt.subplots()
                    ax.quiver(self.temp_vec_field[0, :],
                              self.temp_vec_field[1, :],
                              self.temp_vec_field[2, :],
                              self.temp_vec_field[3, :],
                              scale_units='xy',
                              angles='xy',
                              color=clr[int(self.place_locs[i, 4])],
                              scale=scl)#[int(self.place_locs[i, 4])])
                    if not self.hide_goal:
                        tr = self.get_trial_from_t(time)
                        add_goal_zone(ax, self.sim_dict, tr=tr)
                    ax.set_xlim((self.place_locs[:, 0].min() - .5,
                                 self.place_locs[:, 0].max() + .5))
                    ax.set_ylim((self.place_locs[:, 1].min() - .5,
                                 self.place_locs[:, 1].max() + .5))
                    ax.set_xlabel('x')
                    ax.set_ylabel('y')
                    ax.set_title('t = {} ms, scale: 1:{}'.format(time, scl))#[int(self.place_locs[i, 4])]))
                    ax.set_aspect(1)
                    # rewrite the environment limits to start from 0
                    plt.xticks(ticks=self.h_limit, labels=self.h_label)
                    plt.yticks(ticks=self.v_limit, labels=self.v_label)
                    fig.savefig(os.path.join(path, flname), format=frm)
                    plt.close(fig)
            if cell_type == 'border':
                return  # average border plot will always be empty, so there's not much point in making it 
            flname = 'average-{}-vectorfield-'.format(cell_type) + 'weight-{:.0f}ms-{}.{}'.format(time, fl_suffix, frm)
            print('\tWeight: Plotting {} stack-vector field for time {}'.format(cell_type, time) +
                  ' and saving it as {} ...\n'.format(flname))
            fig, ax = plt.subplots()
            ax.quiver(self.temp_vec_field[0, :], self.temp_vec_field[1, :],
                      self.stack_vec_field[0, :] / n, self.stack_vec_field[1, :] / n,
                      scale_units='xy', angles='xy', scale=1)
            if not self.hide_goal:
                tr = self.get_trial_from_t(time)
                add_goal_zone(ax, self.sim_dict, tr=tr)
            ax.set_xlim((self.place_locs[:, 0].min() - .5,
                         self.place_locs[:, 0].max() + .5))
            ax.set_ylim((self.place_locs[:, 1].min() - .5,
                         self.place_locs[:, 1].max() + .5))
            ax.set_xlabel('x')
            ax.set_ylabel('y')
            ax.set_title('average-{}-vectorfield-weight-{:.0f}ms-{} scale:2:1'.format(cell_type, time, fl_suffix))
            ax.set_aspect(1)
            # rewrite the environment limits to start from 0
            plt.xticks(ticks=self.h_limit, labels=self.h_label)
            plt.yticks(ticks=self.v_limit, labels=self.v_label)
            
            fig.savefig(os.path.join(self.fig_path, flname), format=frm)
            plt.close(fig)
            
    def calc_vector_field_stack_at_time(self, time, cell_type=None):
        '''
        Calculates the average vector field as above without plotting. This is useful for animation
        '''

        self.x_vect_pos = np.linspace(-1.2, 1.2, 16)
        self.y_vect_pos = np.linspace(-1.2, 1.2, 16)
        self.temp_vec_field = np.zeros([4, self.x_vect_pos.shape[0] * self.y_vect_pos.shape[0]])
        n = 0
        for j in range(self.x_vect_pos.shape[0]):
            for k in range(self.y_vect_pos.shape[0]):
                self.temp_vec_field[0, n] = self.x_vect_pos[j]
                self.temp_vec_field[1, n] = self.y_vect_pos[k]
                n += 1

        self.stack_vec_field = np.zeros([2, self.x_vect_pos.shape[0] * self.y_vect_pos.shape[0]])
        vector_field = self.vector_field(time)
        for i in range(len(vector_field[0, :])):
            self.vector_grid(vector_field, i, self.place_locs[i, 4])
            if self.place_locs[i, 4] != 2:
                self.stack_vec_field = self.stack_vec_field + self.temp_vec_field[2:4, :]
                
        return self.temp_vec_field, self.stack_vec_field, n
            
    def plot_vector_field_all(self, fl_suffix='', frm='pdf'):
        '''
        sums up the individual vector fields from all populations

        Parameters
        ----------
        fl_suffix : TYPE, optional
            DESCRIPTION. The default is ''.
        frm : TYPE, optional
            DESCRIPTION. The default is 'pdf'.
            
        Returns
        -------
        None.

        '''
        self.get_times_from_DA(dop_flname='dopamine_p-0.gdf')
        
        self.x_vect_pos = np.linspace(-1.2, 1.2, 16)
        self.y_vect_pos = np.linspace(-1.2, 1.2, 16)
        self.temp_vec_field = np.zeros([4, self.x_vect_pos.shape[0] * self.y_vect_pos.shape[0]])
        n = 0
        for j in range(self.x_vect_pos.shape[0]):
            for k in range(self.y_vect_pos.shape[0]):
                self.temp_vec_field[0, n] = self.x_vect_pos[j]
                self.temp_vec_field[1, n] = self.y_vect_pos[k]
                n += 1

        for time in self.times:
            self.stack_vec_field = np.zeros([2, self.x_vect_pos.shape[0] * self.y_vect_pos.shape[0]])
            path = os.path.join(self.fig_path, "VectorField_" + str(int(time)) + "ms")
            if not os.path.exists(path):
                os.system("mkdir " + path)
            self.read_files(cell_type='place', quiet=True)
            vector_field = self.vector_field(time)
            for i in range(len(vector_field[0, :])):
                self.vector_grid(vector_field, i, self.place_locs[i, 4])
                if self.place_locs[i, 4] != 2:
                    self.stack_vec_field = self.stack_vec_field + self.temp_vec_field[2:4, :]
                    
            self.read_files(cell_type='grid', quiet=True)
            vector_field = self.vector_field(time)
            for i in range(len(vector_field[0, :])):
                self.vector_grid(vector_field, i, self.place_locs[i, 4])
                if self.place_locs[i, 4] != 2:
                    self.stack_vec_field = self.stack_vec_field + self.temp_vec_field[2:4, :]
                
                
            flname = 'complete-vectorfield-weight-{:.0f}ms-{}.{}'.format(time, fl_suffix, frm)
            print('\tWeight: Plotting complete stack-vector field for time {}'.format(time) +
                  ' and saving it as {} ...\n'.format(flname))
            fig, ax = plt.subplots()
            ax.quiver(self.temp_vec_field[0, :], self.temp_vec_field[1, :],
                      self.stack_vec_field[0, :] / n, self.stack_vec_field[1, :] / n,
                      scale_units='xy', angles='xy', scale=1)
            if not self.hide_goal:
                tr = self.get_trial_from_t(time)
                add_goal_zone(ax, self.sim_dict, tr=tr)

            
            ax.set_xlim((self.h_limit[0] - .5, self.h_limit[1] + .5))
            ax.set_ylim((self.v_limit[0] - .5, self.v_limit[1] + .5))
            ax.set_xlabel('x')
            ax.set_ylabel('y')
            ax.set_title('complete-vectorfield-weight-{:.0f}ms-{}'.format(time, fl_suffix))

            ax.set_aspect(1)
            # rewrite the environment limits to start from 0
            plt.xticks(ticks=self.h_limit, labels=self.h_label)
            plt.yticks(ticks=self.v_limit, labels=self.v_label)
            
            fig.savefig(os.path.join(self.fig_path, flname), format=frm)
            plt.close(fig)

    def get_times_from_DA(self, dop_flname, plot_selective=False, max_times=4):
        """
        gets time points where the vector fields change due to STDP learning
        """
        print('\tWeight: Getting time points for vector fields' +
              ' from dopamine spikes stored in {} ...\n'.format(dop_flname))
        try:
            self.dopamine = SpikefileNest(self.data_path, dop_flname)
            self.dopamine.read_spike_files()
            dop_spks = self.dopamine.spk_data.get_group(0).time.values
            ids = np.hstack((np.where(np.abs(np.diff(dop_spks) - 0.1) > 1e-2)[0], -1))
            self.times = np.hstack((0, dop_spks[ids],
                                    dop_spks[ids] + 10))
        except ValueError:
            print("Reward was not found in this session!")
            
        #print(self.times)
        #max_num_trs = self.sim_dict['max_num_trs']
       # self.times = self.times[0:min(len(self.times), max_num_trs)]
        if plot_selective:
            if len(self.times) > max_times:
                dummy1 = self.times[0:int((max_num_trs - max_times) / 2)]
                dummy2 = self.times[int((max_num_trs + max_times) / 2):max_num_trs]
                self.times = np.concatenate((dummy1, dummy2), axis=None)
                #print(self.times)
                
    def vector_field_batch(self, fl_suffix='', frm='pdf', cell_type='layer2', border_flag=False, show_obs=False):
  
        self.read_files(cell_type=cell_type)
        if cell_type == 'place':
            self.get_times_from_DA(dop_flname='dopamine_p-0.gdf')
        elif cell_type == 'layer2':
            self.get_times_from_DA(dop_flname='dopamine_p-0.gdf')            
        elif cell_type == 'grid':
            self.get_times_from_DA(dop_flname='dopamine_g-0.gdf')
        elif cell_type == 'border':
            self.get_times_from_DA(dop_flname='dopamine_b-0.gdf')
            self.get_init_ws()
            self.get_action_vecs()
            self.get_firing_fields(filename='borderID_pos.dat')
            self.w_range = [0, 1]
            self.times = [0]
        else:
            raise ValueError('cell_type must be provided to plot_vector_field')
            
        fields = []
        for time in self.times:
            fields.append(self.vector_field(time, normalize=False))
            
        all_fields, colors = Weight.trim_outliers_zscore(np.hstack(fields))
        all_fields = Weight.normalize_vec(all_fields, self.x2_range, self.y2_range)
        split_fields = np.split(all_fields, len(self.times), axis=1)
        colors = np.split(colors, len(self.times), axis=1)
        
        cmap = ListedColormap(['black', 'red'])
        norm = BoundaryNorm([0, 2, 4], 2)             # Boundary values are arbitrary since each value is set explicitly

        for i, field in enumerate(split_fields):
            flname = 'vectorfield-weight_{}-{:.0f}ms-{}.{}'.format(cell_type[0], self.times[i], fl_suffix, frm)
            print('\tWeight: Plotting vector field for time {}'.format(self.times[i]) +
                  ' and saving it as {} ...\n'.format(flname))
            fig, ax = plt.subplots()
            
            q = ax.quiver(self.place_locs[:, 0],
                      self.place_locs[:, 1],
                      field[0, :],
                      field[1, :],
                      colors[i],
                      scale_units='xy',
                      angles='xy',
                      norm=norm,
                      cmap=cmap
                      )
            ax.set_xlim(self.h_limit)
            ax.set_ylim(self.v_limit)
            ax.set_xlabel('x')
            ax.set_ylabel('y')
            ax.set_title('t = {} ms'.format(self.times[i]))
            ax.set_aspect(1)
            # rewrite the environment limits to start from 0
            plt.xticks(ticks=self.h_limit, labels=self.h_label)
            plt.yticks(ticks=self.v_limit, labels=self.v_label)
            plt.quiverkey(q, 1.2, .9, .2, 'real', color='k', labelpos='E')
            plt.quiverkey(q, 1.2, .8, .2, 'trimmed', color='r', labelpos='E')
            '''
            if cell_type == 'border' and show_obs:
                if self.sim_dict['environment']['obstacles']['flag']:
                    self.get_firing_fields(filename='obstacleID_pos.dat')
                    vector_field = self.vector_field(time)
                    ax.quiver(self.place_locs[:, 0],
                    self.place_locs[:, 1],
                    vector_field[0, :],
                    vector_field[1, :],
                    scale_units='xy',
                    angles='xy',
                    scale=1.8)
            '''
            if not self.hide_goal:
                tr = self.get_trial_from_t(time)
                if tr <= self.sim_dict['max_num_trs']: 
                    add_goal_zone(ax, self.sim_dict, tr=tr)
                else:
                    print(f'Warning: found dopamine spikes after {self.sim_dict["max_num_trs"]} trials concluded')
            
            if border_flag:
                self.vector_border(ax, ls='dotted')
            fig.savefig(os.path.join(self.fig_path, flname), format=frm)
            print('fig is saved')
            plt.close(fig)
    def plot_mean_weight_l2(self, fl_suffix='', frm='pdf'):
        """
        plots the vector feedforward weight of each PlACE cell and represents
        an arrow at the topological position of that cell

        """
        if cell_type == 'place':
            self.get_times_from_DA(dop_flname='dopamine_p-0.gdf')
        elif cell_type == 'layer2':
            self.get_times_from_DA(dop_flname='dopamine_l2-0.gdf') 
            
        for time in self.times:
            flname = 'layer2_Graph-{}-{:.0f}ms-{}.{}'.format(phase,time,fl_suffix, frm)
            print('\tWeight: Plotting weight graph for time {}'.format(time) +
                  ' and saving it as {} ...\n'.format(flname))
            fig, ax = plt.subplots()
            Wmean, wmax, maxid = self.vector_field_l2(time)
            ax.pcolormesh(self.l2_locs[:, 0],
                      self.l2_locs[:, 1],
                      Wmean[0, :])
            ax.set_xlim((self.l2_locs[:, 0].min() - .5,
                         self.l2_locs[:, 0].max() + .5))
            ax.set_xlim((self.l2_locs[:, 1].min() - .5,
                         self.l2_locs[:, 1].max() + .5))
            ax.set_xlabel('x (a.u.)')
            ax.set_ylabel('y (a.u.)')
            ax.set_title('t = {} ms'.format(time))
            ax.set_aspect(1)
            # rewrite the environment limits to start from 0
            plt.xticks(ticks=self.h_limit, labels=self.h_label)
            plt.yticks(ticks=self.v_limit, labels=self.v_label)
            
            border_flag = True
            if border_flag:
                self.vector_border(ax)
            fig.savefig(os.path.join(self.fig_path, flname), format=frm)
            plt.close(fig)

    def vector_field_l2(self, time):
        """
        calculates the vectorfield at the given time layer 2

        Parameters
        ----------
        time : float
            time of the simulation, where the vectorfield is demanded

        Returns
        -------
        weight_field : np.array
            vectorfielddata_grp

        """
        print('\tWeight: Computing weight matrix for vector field ...')
       # if time == 0:
        #    W = self.get_init_weight_matrix(self.init_ws)
        #else:
         #   if not hasatttimer(self, 'init_w_test'):
          #      self.get_init_weight_matrix(self.init_ws)
        W = self.get_weight_matrix(time)
        W = Weight.normalize(W, self.w_range)
       # weight_field = self.action_dirs.dot(W)
        #weight_field = Weight.normalize_vec(weight_field,
                                          #  self.x_range,
                                           # self.y_range)
        W_mean = W.mean(0)
        W_max = W.max(0)
        W_max_post_id = W.argmax(0)
        #        for cell_num, cell in enumerate(self.place_locs):
        # if cell[4] == 2:
        #     weight_field[0][cell_num] = 0
        #     weight_field[1][cell_num] = 0
        return W_mean , W_max , W_max_post_id

    def plot_W_mean(self, fl_suffix='', frm='pdf',N_plots=10):
        
        flname = 'avrg_weight-{}.{}'.format(fl_suffix, frm)
        
        #Group data from weight recorder by the time and pre-synaptic spike and calculate mean weights for each pair
        ind=np.linspace(0,10,N_plots,dtype=int)
        neuron_max=np.array(self.data['pre'].value_counts().index[ind])
        data_grp_mean = self.data.groupby(['time','pre']).mean()
        W_mean=[] 
        t=[]
        W_t=[] 
        times=[]
        for i, n in enumerate(neuron_max):
            for k, index in enumerate(data_grp_mean.index):
                if index[1]==n:
                    W_mean.append(np.array(data_grp_mean[data_grp_mean.index==index]['weight']))
                    t.append(index[0])
            
            W_mean=np.reshape(np.array(W_mean),(1,-1))        
            W_t.append(W_mean)
            times.append(t)
            W_mean=[]
            t=[]
        
        self.read_sim_data(sim_file='network_params_spikingnet.json')
        net_data = self.sim_dict
        cell = self.filename.split('-')[0]
        N_cells = net_data[cell]["num_neurons"]
        W_t = np.zeros((len(self.times),N_plots))
        index=np.linspace(0,N_cells-1,N_plots,dtype=int)
        for t, time in enumerate(self.times):
            W_mean = self.compute_avrg_weight_matrix(time)[index]
            W_t[t,:] = W_mean
        #print(W_mean.shape)    
            
        fig,ax = plt.subplots()
        for i in range(N_plots):
            ax.plot(times[i],W_t[i][0]) #,label='Place cell '+str(index[i]))
        ax.set(xlabel='time', ylabel='averge weight')
#        ax.legend()
        fig.savefig(os.path.join(self.fig_path, flname), format=frm)
    def plot_delta_w_single(self, start=1, end=None, pop='place', frm='pdf'):
        """
        plots the change in the vector field across trials
        Warning: delta_W_helper should generally be used instead of this 
        function, as it handles normalization much better
        
        Parameters
        ----------
        start : int
            starting trial to calculate
        end : int
            ending trial to calculate
        """
        self.read_files(cell_type=pop)
        if end == None or end > self.sim_dict['max_num_trs']:
            end = self.sim_dict['max_num_trs']
        if start < 1:
            start = 1

        start_t = self.tr_start_times.at[start, 'time']
        end_t = self.tr_end_times.at[end, 'time']
        
        start_field = self.vector_field(start_t*1000)
        end_field = self.vector_field(end_t*1000)
        delta_field = end_field - start_field
        delta_sum = np.sum(delta_field, axis=1)   
        # trim outliers and mark them for recoloring
        delta_field, outlier_i = Weight.trim_outliers_zscore(delta_field, threshold=3)
        cmap = ListedColormap(['black', 'red'])
        norm = BoundaryNorm([0, 2, 4], 2)             # Boundary values are arbitrary 
        arrow_c = np.full_like(delta_field[0, :], 1)  # since each value is set explicitly
        np.put(arrow_c,outlier_i, 3)

        delta_field = Weight.normalize_vec(delta_field,
                                                self.x2_range,
                                                self.y2_range)
        
        flname = '{}_vectorfield-delta_tr{}-{}.{}'.format(pop, start, end, frm)
        title = fr'$ \Delta w _{{tr~{start} - tr~{end}}}: {start_t:.2f}s-{end_t:.2f}s$'
        if start == end:
            flname = '{}_vectorfield-delta_tr{}.{}'.format(pop, start, frm)
            print('\tWeight: Plotting vector field delta for trial {}'.format(start) +
              ' and saving it as {} ...\n'.format(flname))
            title = fr'$ \Delta w _{{tr~{start}}}: {start_t:.2f}s-{end_t:.2f}s$'
        else:
            print('\tWeight: Plotting vector field delta for trials {} - {}'.format(start, end) +
              ' and saving it as {} ...\n'.format(flname))      
        fig, ax = plt.subplots()
        
        q = ax.quiver(self.place_locs[:, 0],
                  self.place_locs[:, 1],
                  delta_field[0, :],
                  delta_field[1, :],
                  arrow_c,
                  scale_units='xy',
                  angles='xy',
                  scale=0.5,
                  norm=norm,
                  cmap=cmap)
        ax.set_xlim(self.h_limit)
        ax.set_ylim(self.v_limit)
        ax.set_xlabel('x')
        ax.set_ylabel('y')
        ax.set_title('Trials {} - {} (t={:.2f}s - {:.2f}s)'.format(start, end, start_t, end_t))
        ax.set_title(title)
        ax.set_aspect(1)
        # rewrite the environment limits to start from 0
        plt.xticks(ticks=self.h_limit, labels=self.h_label)
        plt.yticks(ticks=self.v_limit, labels=self.v_label)
        plt.quiverkey(q, 1.2, .9, .2, 'real', color='k', labelpos='E')
        plt.quiverkey(q, 1.2, .8, .2, 'trimmed', color='r', labelpos='E')
        
       # if not self.hide_goal:
          #  add_goal_zone(ax, self.sim_dict, tr=1)
        
        '''
        if self.env_dict['environment']['obstacles']['flag']:
            add_obstacles(ax, self.env_dict)
        '''
        fig.savefig(os.path.join(self.fig_path, flname), format=frm)
        plt.close(fig)
        
        return delta_sum
    

