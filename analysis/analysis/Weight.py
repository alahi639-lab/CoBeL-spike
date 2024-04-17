"""
this file plots vector fields
"""
import os
import copy
import json
import pandas as pd
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
from .SpikefileNest import SpikefileNest
from .PlotHelper import add_goal_zone, add_obstacles
from matplotlib.colors import ListedColormap, BoundaryNorm

class Weight():
    """
    Represents a weight file. This is used for visualizing the connections between
    spatially distributed cell populations (i.e. place/grid) and the action cell population.
    """

    def __init__(self, data_path, cell_type, fig_path=None, times=[0], quiet=False):
        self.cell_type = cell_type
        self.filename = f'{cell_type}-0.csv'
        self.file_path = os.path.join(data_path, self.filename)
        self.data_path = data_path
        self.fig_path = fig_path
        self.times = times

        if not quiet:
            print(f"Starting connections weights data from {self.filename} ...\n")

        if not os.path.exists(self.file_path) and not quiet:
            print(f'Could not find {self.filename}. Check whether the data file exists and whether the path to the file is correct!')

        if fig_path is not None and not os.path.exists(fig_path):
            os.makedirs(fig_path)

        self.read_sim_data()
        self.get_trial_data()

        # Used to rewrite the environment limits to start from 0
        env_limits = self.env_dict['environment']['openfield']
        self.hide_goal = self.env_dict['environment']['goal']['hide_goal']
        self.h_limit = [env_limits['xmin_position'], env_limits['xmax_position']]
        self.v_limit = [env_limits['ymin_position'], env_limits['ymax_position']]
        self.h_label = [0, self.h_limit[1] - self.h_limit[0]]
        self.v_label = [0, self.v_limit[1] - self.v_limit[0]]
        
        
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
        
        
    def get_trial_from_t(self, spike_time):
        spike_time /= 1000  # Convert from ms to s
        trial = 1
        for time in self.tr_start_times.time:
            if time < spike_time:
                trial += 1
            else:
                return trial
        return trial


    def read_sim_data(self, data_path='../openfield', sim_file='sim_params.json', env_file='env_params.json'):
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
            

    def read_files(self, cell_type=None, quiet=False):
        """
        Reads the weight, action vector and place field files and 
        writes them into the object.
        
        Parameters
        ----------
        cell_type : string
            The desired cell population to retreive data for. If no cell_type is specified the cell type specified in the initialization is used. The default is 'None'.

        Returns
        -------
        None.
        """

        # Border cells have constant weights throughout simulations
        if cell_type == 'border':
            self.w_range = [0, 1]
            self.times = [0]
            cell_type = 'border'
        else:
            if not quiet:
                print('\tWeight: Reading weight file: {}\n'.format(self.file_path))
            
            if cell_type is None:
                cell_type = self.cell_type
    
            data = pd.read_csv(self.file_path, sep='\t', names=['pre', 'post', 'time', 'weight', 'N'])
    
            self.data = data.drop('N', axis=1)
            w_min = data.weight.values.min()
            w_max = data.weight.values.max()
            self.w_range = np.array([w_min, w_max])

        self.get_init_ws(quiet=quiet)
        self.get_action_vecs(quiet=quiet)
        self.get_firing_fields(filename=(cell_type + 'ID_pos.dat'), quiet=quiet)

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

    def get_firing_fields(self, filename, quiet=False):
        """
        Reads the firing field file and writes it into the object.
        """
        if not quiet:
            print('\tWeight: Getting firing fields from {} ...\n'.format(filename))

        self.pre_fields = pd.read_csv(os.path.join(self.data_path, filename),
                                      sep='\t')

        self.pre_ids = self.pre_fields.id.values
        self.place_locs = self.pre_fields.to_numpy()[:, 1:]

        self.x_range = np.array([0, np.diff(np.unique(self.place_locs[:, 0]))[0]])
        self.y_range = np.array([0, np.diff(np.unique(self.place_locs[:, 1]))[0]])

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
        
    def plot_vector_field(self, fl_suffix='', frm='pdf', cell_type='place', border_flag=False, show_obs=False):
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
        self.read_files(cell_type=cell_type)
        scale = 0
        if cell_type == 'place':
            self.get_times_from_DA(dop_flname='dopamine_p-0.gdf')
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
                    scl = 30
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
                    # ax.set_xlabel('x')
                    # ax.set_ylabel('y')
                    self.title = True
                    if self.title:
                        # ax.set_title('t = {} ms, scale: 1:{}'.format(time, scl))#[int(self.place_locs[i, 4])]))
                        ax.set_title('Trial: {} '.format(tr))#[int(self.place_locs[i, 4])]))
                        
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
                      scale_units='xy', angles='xy', scale=1,color = "b")
            if not self.hide_goal:
                tr = self.get_trial_from_t(time)
                add_goal_zone(ax, self.sim_dict, tr=tr)
            ax.set_xlim((self.place_locs[:, 0].min() - .5,
                         self.place_locs[:, 0].max() + .5))
            ax.set_ylim((self.place_locs[:, 1].min() - .5,
                         self.place_locs[:, 1].max() + .5))
            # ax.set_xlabel('x')
            # ax.set_ylabel('y')
            if self.title:
                # ax.set_title('average-{}-vectorfield-weight-{:.0f}ms-{} scale:2:1'.format(cell_type, time, fl_suffix))
                ax.set_title('Trial: {} '.format(tr))#[int(self.place_locs[i, 4])]))

            ax.set_aspect(1)
            # rewrite the environment limits to start from 0
            plt.xticks(ticks=self.h_limit, labels=self.h_label)
            plt.yticks(ticks=self.v_limit, labels=self.v_label)
            
            fig.savefig(os.path.join(self.fig_path, flname), format=frm,dpi = 300)
            plt.close(fig)
            
    def calc_vector_field_stack_at_time(self, time, cell_type=None):
        '''
        Calculates the average vector field as above without plotting. This is useful for animation
        '''
#        if cell_type == 'place':
#            self.get_times_from_DA(dop_flname='dopamine_p-0.gdf')
#        elif cell_type == 'grid':
#            self.get_times_from_DA(dop_flname='dopamine_g-0.gdf')
#        elif cell_type == 'border':
#            self.get_times_from_DA(dop_flname='dopamine_b-0.gdf')
#            self.get_init_ws()
#            self.get_action_vecs()
#            self.get_firing_fields(filename='borderID_pos.dat')
#            self.w_range = [0, 1]
#            self.times = [0]
#        else:
#            raise ValueError('cell_type must be provided to plot_vector_field_stack')
        self.x_vect_pos = np.linspace(-1.2, 1.2, 16)
        self.y_vect_pos = np.linspace(-1.2, 1.2, 16)
        self.temp_vec_field = np.zeros([4, self.x_vect_pos.shape[0] * self.y_vect_pos.shape[0]])
        n = 0
        for j in range(self.x_vect_pos.shape[0]):
            for k in range(self.y_vect_pos.shape[0]):
                self.temp_vec_field[0, n] = self.x_vect_pos[j]
                self.temp_vec_field[1, n] = self.y_vect_pos[k]
                n += 1

#        for time in self.times:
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
#            ax.set_xlim((self.place_locs[:, 0].min() - .5,
#                         self.place_locs[:, 0].max() + .5))
#            ax.set_ylim((self.place_locs[:, 1].min() - .5,
#                         self.place_locs[:, 1].max() + .5))
            
            ax.set_xlim((self.h_limit[0] - .5, self.h_limit[1] + .5))
            ax.set_ylim((self.v_limit[0] - .5, self.v_limit[1] + .5))
            # ax.set_xlabel('x')
            # ax.set_ylabel('y')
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

        max_num_trs = self.sim_dict['max_num_trs']
        self.times = self.times[0:min(len(self.times), max_num_trs)]
        if plot_selective:
            if len(self.times) > max_times:
                dummy1 = self.times[0:int((max_num_trs - max_times) / 2)]
                dummy2 = self.times[int((max_num_trs + max_times) / 2):max_num_trs]
                self.times = np.concatenate((dummy1, dummy2), axis=None)
                print(self.times)
                
    def vector_field_batch(self, fl_suffix='', frm='pdf', cell_type='place', border_flag=False, show_obs=False):
        """
        """
        self.read_files(cell_type=cell_type)
        if cell_type == 'place':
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
        all_fields = Weight.normalize_vec(all_fields, self.x_range, self.y_range)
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
            # ax.set_xlabel('x')
            # ax.set_ylabel('y')
            ax.set_title('t = {} ms'.format(self.times[i]))
            ax.set_aspect(1)
            # rewrite the environment limits to start from 0
            plt.xticks(ticks=self.h_limit, labels=self.h_label)
            plt.yticks(ticks=self.v_limit, labels=self.v_label)
            plt.quiverkey(q, 1.2, .9, .2, 'real', color='k', labelpos='E')
            plt.quiverkey(q, 1.2, .8, .2, 'trimmed', color='r', labelpos='E')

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
                
    def delta_w_helper(self, n_t=None, tr_list=None, pop='place', frm='pdf', plot_all=True, rotate_dir=None, calc_all_goals=False, save_all_vecs=True):
        """
        Calls plot_delta_w() repeatedly for many trial subdivisions.
        Normalization is done across all requested trial subdivisions,
        allowing them to be easily compared to one another.
        
        Parameters
        ----------
        n_t : int
            number of trials to include in each plot_delta_w call
            should be a positive integer
        tr_list : list
            explicit list of start-end pairs to designate which trials
            to group in each plow_delta_w call
        pop : str
            cell population to examine
        frm : str
            file format to save plots as
        plot_all : bool
            If True, plots an additional delta_w plot for all trials
        rotate_dir : tuple
            If given, the plots will include additional vectors showing
            how directly the original vector points to the goal area; vectors
            which point directly at the goal area will be rotated to point
            in the direction given by this parameter
        calc_all_goals : bool
            if True, this calculates a rotated vector field for each goal position
            for each trial pair. A rotate_dir must also be given.
        """
        param_list = []
        if n_t is not None and tr_list is None:
            # This splits all trials into start-end pairs of the desired size
            r = self.sim_dict['max_num_trs'] % n_t
            q = self.sim_dict['max_num_trs'] // n_t
            param_list = [[1+i*n_t, n_t*(i+1)] for i in range(q)]
            
            # Handles trials which do not evenly fit into the desired size
            if r != 0:
                param_list.append([q*n_t+1, q*n_t+r])
            
            if plot_all:
                param_list.append([1, self.sim_dict['max_num_trs']])
            param_list=np.array(param_list)
        elif n_t is None and tr_list is not None:
            param_list = np.array(tr_list)
        else:
            raise ValueError('Delta_W plotter must receive exactly one trial selection parameter (n_t XOR tr_list)')
        
        fields, times, goal_locs = [], [], []
        tr_starts, tr_ends, goal_xs, goal_ys, r_v_sum_list = [], [], [], [], []
        
        all_goal_locs = self.tr_params.drop_duplicates(subset=['goal_x', 'goal_y'])[['trial_num','goal_x', 'goal_y']]

        for pair in param_list:
            end_tr_dat = self.tr_params[self.tr_params['trial_num']==pair[-1]] # Takes last goal zone if multiple are used across the trials
            goal_locs.append((end_tr_dat['goal_x'].to_numpy()[0], end_tr_dat['goal_y'].to_numpy()[0]))
            field, time = self.calc_delta_w(pair[0], pair[1], pop=pop)
            fields.append(field)
            times.append(time)
        
        all_fields, colors = Weight.trim_outliers_zscore(np.hstack(fields))
        all_fields = Weight.normalize_vec(all_fields, self.x_range, self.y_range)
        split_fields = np.split(all_fields, len(param_list), axis=1)
        colors = np.split(colors, len(param_list), axis=1)
        
        for i, field in enumerate(split_fields):
            params = (param_list[i][0], param_list[i][1], times[i][0], times[i][1], colors[i])
            if rotate_dir is not None:
                if calc_all_goals:
                    # TODO: the current design for this block could be improved
                    # by creating a function to reduce the redundancy of code 
                    # run in each inner loop cycle/else block
                    for j, goal_dat in all_goal_locs.iterrows():
                        goal_x, goal_y = goal_dat['goal_x'], goal_dat['goal_y']
                        goal = (goal_x, goal_y)
                        rotated_field = self.rotate_vec_grid(field, goal, rotate_dir)          # The normalized field, for plotting
                        rotated_field_real = self.rotate_vec_grid(fields[i], goal, rotate_dir) # The non-normalized field, for saving
                        self.plot_delta_w(params, field, rotated_field=rotated_field, 
                                          plot_tr_goal=goal_dat['trial_num'], pref=f'goal({goal_x},{goal_y})rotated-')
                        r_v_sum_list.append(np.sum(rotated_field_real, axis=1))
                        tr_starts.append(params[0])
                        tr_ends.append(params[1])
                        goal_xs.append(goal_x)
                        goal_ys.append(goal_y)
                        if save_all_vecs:
                            df = pd.DataFrame({'gridpos_x': self.place_locs[:, 0],
                                           'gridpos_y': self.place_locs[:, 1],
                                           'vector_x': rotated_field_real[0, :],
                                           'vector_y': rotated_field_real[1, :]})
                            if params[0] == params[1]: # If start == end (delta across 1 trial)
                                fl_name = f'delta_w_rotated_tr{params[0]}_goal({goal_x},{goal_y}).dat'
                            else:
                                fl_name = f'delta_w_rotated_tr{params[0]}-{params[1]}_goal({goal_x},{goal_y}).dat'
                            df.to_csv(os.path.join(self.fig_path, fl_name), sep='\t')
                else:
                    rotated_field = self.rotate_vec_grid(field, goal_locs[i], rotate_dir)  # The normalized field, for plotting
                    rotated_field_real = self.rotate_vec_grid(fields[i], goal_locs[i], rotate_dir) # The non-normalized field, for saving
                    self.plot_delta_w(params, field, rotated_field=rotated_field, pref='rotated-')
                    r_v_sum_list.append(np.sum(rotated_field_real, axis=1))
                    tr_starts.append(params[0])
                    tr_ends.append(params[1])
                    goal_xs.append(goal_locs[i][0])
                    goal_ys.append(goal_locs[i][1])
                    if save_all_vecs:
                        df = pd.DataFrame({'gridpos_x': self.place_locs[:, 0],
                                           'gridpos_y': self.place_locs[:, 1],
                                           'vector_x': rotated_field_real[0, :],
                                           'vector_y': rotated_field_real[1, :]})
                        if params[0] == params[1]: # If start == end (delta across 1 trial)
                            fl_name = f'delta_w_rotated_tr{params[0]}.dat'
                        else:
                            fl_name = f'delta_w_rotated_tr{params[0]}-{params[1]}.dat'
                        df.to_csv(os.path.join(self.fig_path, fl_name), sep='\t')
            else:
                self.plot_delta_w(params, field)
        
        
        if rotate_dir is not None:
            r_v_sum_list = np.array(r_v_sum_list)
            df = pd.DataFrame({'trial_start':tr_starts, 
                               'trial_end':tr_ends,
                               'goal_x':goal_xs,
                               'goal_y':goal_ys,
                               'vector_sum_x':r_v_sum_list[:, 0],
                               'vector_sum_y':r_v_sum_list[:, 1]})
            fl_name = 'rotated_vector_sums.dat'
            if calc_all_goals:
                fl_name = 'all_goals_' + fl_name
            df.to_csv(os.path.join(self.fig_path, fl_name), sep='\t')
            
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

    def plot_delta_w(self, params, field, plot_tr_goal=None, rotated_field=None, pop='place', frm='pdf', pref=''):
        """
        Plots a single delta_w plot, using params given by delta_w_helper.
        """
        start, end, start_t, end_t, colors = params
        if plot_tr_goal is None:
            plot_tr_goal = end
        rotated_vec_sum = 0 
        
        cmap = ListedColormap(['black', 'red'])
        norm = BoundaryNorm([0, 2, 4], 2)             # Boundary values are arbitrary since each value is set explicitly

        flname = '{}{}_vectorfield-delta_tr{}-{}.{}'.format(pref, pop, start, end, frm)
        title = fr'$ \Delta w _{{[tr~{start}, tr~{end}]}}: {start_t:.2f}s-{end_t:.2f}s$'
        if start == end:
            flname = '{}{}_vectorfield-delta_tr{}.{}'.format(pref, pop, start, frm)
            print('\tWeight: Plotting vector field delta for trial {}'.format(start) +
              ' and saving it as {} ...\n'.format(flname))
            title = fr'$ \Delta w _{{tr~{start}}}: {start_t:.2f}s-{end_t:.2f}s$'
        else:
            print('\tWeight: Plotting vector field delta for trials {} - {}'.format(start, end) +
              ' and saving it as {} ...\n'.format(flname))      
        fig, ax = plt.subplots()
        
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
        # ax.set_xlabel('x')
        # ax.set_ylabel('y')
        ax.set_title('Trials {} - {} (t={:.2f}s - {:.2f}s)'.format(start, end, start_t, end_t))
        ax.set_title(title)
        ax.set_aspect(1)
        # rewrite the environment limits to start from 0
        plt.xticks(ticks=self.h_limit, labels=self.h_label)
        plt.yticks(ticks=self.v_limit, labels=self.v_label)
        plt.quiverkey(q, 1.2, .9, .2, 'real', color='k', labelpos='E')
        plt.quiverkey(q, 1.2, .8, .2, 'trimmed', color='r', labelpos='E')
        
        if not self.hide_goal:
            add_goal_zone(ax, self.sim_dict, tr=plot_tr_goal)
        
        if self.env_dict['environment']['obstacles']['flag']:
            add_obstacles(ax, self.env_dict)
        
        fig.savefig(os.path.join(self.fig_path, flname), format=frm)
        plt.close(fig)
        
        return rotated_vec_sum
    
    def calc_delta_w(self, start=1, end=None, pop='place'):
        """
        calculates the change in the vector field across trials
        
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
        
        start_field = self.vector_field(start_t*1000, normalize=False)
        end_field = self.vector_field(end_t*1000, normalize=False)
        delta_field = end_field - start_field
#        delta_sum = np.sum(delta_field, axis=1)   
        
        return delta_field, (start_t, end_t)
                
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
                                                self.x_range,
                                                self.y_range)
        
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
        # ax.set_xlabel('x')
        # ax.set_ylabel('y')
        ax.set_title('Trials {} - {} (t={:.2f}s - {:.2f}s)'.format(start, end, start_t, end_t))
        ax.set_title(title)
        ax.set_aspect(1)
        # rewrite the environment limits to start from 0
        plt.xticks(ticks=self.h_limit, labels=self.h_label)
        plt.yticks(ticks=self.v_limit, labels=self.v_label)
        plt.quiverkey(q, 1.2, .9, .2, 'real', color='k', labelpos='E')
        plt.quiverkey(q, 1.2, .8, .2, 'trimmed', color='r', labelpos='E')
        
        if not self.hide_goal:
            add_goal_zone(ax, self.sim_dict, tr=end)
        
        if self.env_dict['environment']['obstacles']['flag']:
            add_obstacles(ax, self.env_dict)
        
        fig.savefig(os.path.join(self.fig_path, flname), format=frm)
        plt.close(fig)
        
        return delta_sum
    
    def vector_field(self, time, normalize=True):
        """
        calculates the vectorfield at the given time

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
            W = self.get_init_weight_matrix(self.init_ws)
        else:
            if not hasattr(self, 'init_w_mat'):
                self.get_init_weight_matrix(self.init_ws)
            W = self.get_weight_matrix(time)
        W = Weight.normalize(W, self.w_range)
        weight_field = self.action_dirs.dot(W)
        if normalize:
            weight_field = Weight.normalize_vec(weight_field,
                                                self.x_range,
                                                self.y_range)

#        for cell_num, cell in enumerate(self.place_locs):
#            if cell[4] == 2:
#                weight_field[0][cell_num] = 0
#                weight_field[1][cell_num] = 0
        return weight_field

    def get_weight_matrix(self, T):
        print('\tWeight: Computing weight matrix for t={}ms\n'.format(T))
        data_grp = self.data[self.data.time < T].groupby(by=['pre', 'post'])
        grp_keys = data_grp.groups.keys()

        W = copy.deepcopy(self.init_w_mat)

        for id_pr, pre in enumerate(self.pre_ids):
            for id_po, post in enumerate(self.post_ids):
                if (pre, post) in grp_keys:
                    W[id_po, id_pr] = data_grp.get_group((pre, post)).weight.values[-1]

        return W

    def get_init_weight_matrix(self, W):
        print('\tWeight: Computing weight matrix for t=0 ms\n')

        self.init_w_mat = np.zeros(shape=(self.post_ids.size, self.pre_ids.size))

        for id_pr, pre in enumerate(self.pre_ids):
            for id_po, post in enumerate(self.post_ids):
                try:
                    self.init_w_mat[id_po, id_pr] = W.weight.values[
                        (W['post'] == post) & (W['pre'] == pre)][0]
                except IndexError:
                    print(f'!!!!!!!!!!!!!!!! ValueError: post:{post} pre:{pre}')
                    exit
        return self.init_w_mat
 
    def get_data_smth(self, bins):
        self.data_smth = self.data.copy(deep=True)

        bins = np.append(bins, [2*bins[-1]- bins[-2]])
        bin_labels = bins[:-1]

        self.data_smth['time_bin'] = pd.cut(self.data_smth['time'], bins=bins, labels=bin_labels, right=False)   
        summed_weights = self.data_smth.groupby(['post', 'time_bin'])['weight'].mean().reset_index()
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
            summed_weights = data_smth.groupby(['post', 'time_bin'])['weight'].mean().reset_index()
            pivoted = summed_weights.pivot(index='post', columns='time_bin', values='weight')
            data_smth = pivoted.fillna(0).values

            if np.min(data_smth) < self.vmin:
                self.vmin = np.min(data_smth)
            
            if np.max(data_smth) > self.vmax:
                self.vmax = np.max(data_smth)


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
        colors = np.full_like(transform[:,0], 1.0, dtype=float).reshape(-1, 1)
        np.put(colors, indices, 3.0)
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
