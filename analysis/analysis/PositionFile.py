#!/usr/bin/env python3

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from analysis import SpikefileNest
from .PlotHelper import add_goal_zone, add_obstacles, add_tmaze, add_all_goal_zones
from scipy.interpolate import griddata


class PositionFile():
    """
    Representing a position file.
    """
    def __init__(self, data_path, filename, fig_path):
        print("Starting processing agent's location using json file ...\n")

        self.file_path = os.path.join(data_path, filename)
        if not os.path.exists(self.file_path):
            print('Could not find {}. Check whether the '
                  'data file exists and whether the '
                  'path to the file is correct!'.format(filename))
        if not os.path.exists(fig_path):
            os.makedirs(fig_path)
        self.fig_path = fig_path
        # self.bin_width = 50.0
        # self.ms_scale = 1000.0
        with open('../openfield/network_params_spikingnet.json', 'r') as fl:
            tmp_dict = json.load(fl)
        self.env_extent = tmp_dict['place']['spatial_prop']
        self.fl_type = filename.split('.')[-1]
        self.read_sim_data(data_path=data_path)


    def read_sim_data(self, data_path='../openfield', sim_file='sim_params.json', tr_file='trials_params.dat'):
        """
        loads the simulation parameters from the json file

        Parameters
        ----------
        data_path : TYPE, optional
            DESCRIPTION. The default is '../openfield'.
        sim_file : TYPE, optional
            DESCRIPTION. The default is 'sim_params.json'.

        Returns
        -------
        None.

        """
        self.sim_file_path = os.path.join(data_path, sim_file)
        trial_data_path = os.path.join(data_path, tr_file)
        with open(self.sim_file_path, "r") as f:
            self.sim_dict = json.load(f)     
        with open('../openfield/env_params.json', 'r') as f:
            self.env_dict = json.load(f)
        with open(trial_data_path, 'r') as f:
            self.trial_data = pd.read_csv(f, sep='\t')
            
        
            

        self.sim_env = self.env_dict['sim_env']
        self.env_limit_dic = self.env_dict['environment'][self.sim_env]
        if self.sim_env == 'openfield' or self.sim_env == 'tmaze':
            self.xmin_position = float(self.env_limit_dic['xmin_position'])
            self.xmax_position = float(self.env_limit_dic['xmax_position'])
            self.ymin_position = float(self.env_limit_dic['ymin_position'])
            self.ymax_position = float(self.env_limit_dic['ymax_position'])
            self.opn_fld_xlim = np.array([self.xmin_position, self.xmax_position])
            self.opn_fld_ylim = np.array([self.ymin_position, self.ymax_position])
            self.hide_goal = self.env_dict['environment']['goal']['hide_goal']
        else:
            print("environment {} undefined".format(self.sim_env))
            raise NotImplementedError


    def read_pos_file(self):
        """
        Reads the position file located at `self.file_path`.
        It contains the position, type, firingrate and other parameters of each cell
        
        Returns
        -------
        None.
        """
        print('\tposfile_json: Reading real-time-position file: {} ...\n'.format(self.file_path))

        if self.fl_type == 'json':
            tmp = pd.read_json(self.file_path)
            self.pos_data = tmp.loc['obervation']
        else:
            self.pos_data = []
            tmp = pd.read_csv(self.file_path, sep='\t')
            self.pos_time = tmp.time.values * 1000
            self.pos_xy = tmp.values[:, 2:]
            self.occupancy = tmp.drop_duplicates(subset=['time']).where(tmp['trial'] <= self.sim_dict['max_num_trs'])
            self.grp_data = tmp.groupby(by='trial')
            self.num_trials = self.grp_data.ngroups
            self.tr_ids = list(self.grp_data.groups.keys())
        
            
            if self.sim_dict['max_num_trs'] > self.num_trials:
                print('\nInsufficient number of trials ...\n')

            elif self.sim_dict['max_num_trs'] < self.num_trials:
                self.num_trials = self.sim_dict['max_num_trs']
                self.tr_ids = np.arange(1, self.num_trials + 1)
  
              
    def get_times_from_pos_file(self):
        tmp = pd.read_csv(self.file_path, sep='\t')
        trial_times = []
        for i in range(1, tmp["trial"].nunique()+1):
            trial_data = tmp.loc[tmp["trial"] == i]
            trial_times.append({"trial": i, 
                                "start_time": int(trial_data["time"].values[0]*1000), 
                                "end_time": int(trial_data["time"].values[-1]*1000)})
        return trial_times


    def set_xy_lims(self):
        """
        Sets `self.horiz_lim` and `self.vert_lim`.
        """
        self.horiz_lim = np.array([0, 1]) * self.env_extent['width'] - self.env_extent['width'] / 2
        self.vert_lim = np.array([0, 1]) * self.env_extent['height'] - self.env_extent['height'] / 2
        self.horiz_lab = np.array([0, self.env_extent['width']])
        self.vert_lab = np.array([0, self.env_extent['height']])
        

    # calc optimal path per trial, then run DTW for each trial against that path
    # currently only works for openfield without obstacles
    def calc_DTW_optimal(self, calc_all_goals=False, w=None, opt_path_size=300, space=25, legend_loc='out', formats=['png']):    
        if not hasattr(self, 'grp_data'):
            self.read_pos_file()
        if not hasattr(self, 'vert_lim'):
            self.set_xy_lims()
        if calc_all_goals:
            # This creates a dataframe matching all trials to all unique goal zones
            goal_list = self.trial_data.drop_duplicates(subset=['goal_shape', 'goal_size1', 'goal_size2', 'goal_x', 'goal_y']).drop(columns='trial_num')
            tr_goal_pairs = (pd.concat([goal_list]*len(self.tr_ids), 
                                       keys = self.tr_ids, 
                                       names = ['trial_num'])).reset_index(level=0)
        else:
            tr_goal_pairs = self.trial_data
            
        DTW_dat = []
        
        for i, row in tr_goal_pairs.iterrows():
            # Generate optimal path for this trial
            tr = row['trial_num']
            goal_x, goal_y = row['goal_x'], row['goal_y']
            goal_rad = row['goal_size1'] # TODO: Support for rectangular goals
            start_x, start_y = row['start_x'], row['start_y']
            goal_vec = np.array([goal_x - start_x, goal_y - start_y])
            goal_dir = goal_vec / np.linalg.norm(goal_vec)
            goal_edge_x = goal_x - goal_rad * goal_dir[0]
            goal_edge_y = goal_y - goal_rad * goal_dir[1]
            optimal_path = np.linspace((start_x, start_y), (goal_edge_x, goal_edge_y), opt_path_size)
            # Get trajectory information
            traj = self.grp_data.get_group(tr).drop_duplicates(subset=['time']).to_numpy()[:, 2:]
            fig, ax = plt.subplots()    
            ax.plot(traj[:, 0], traj[:, 1], color='blue', label='traversed path', lw=2.5)
            ax.plot(traj[0, 0], traj[0, 1], marker='o', color='green', label='initial position')
            ax.plot(traj[-1, 0], traj[-1, 1], marker='o', color='red', label='final position')
            ax.plot(optimal_path[:, 0], optimal_path[:, 1], color='red', label=f'optimal path', lw=2.5)
            add_goal_zone(ax, self.sim_dict, tr=tr, lw=2)
            # Calculate DTW matrix
            n = len(traj)
            m = len(optimal_path)
            init_fill = np.inf  # Arbitrarily high distance value
            DTW_mat = np.full((n, m), init_fill)
            DTW_mat[0,0] = 0

            if w is None:
                for i in range(1, n):
                    for j in range(1,m):
                        cost = np.linalg.norm(traj[i] - optimal_path[j])
                        alternatives = np.array([DTW_mat[i-1, j],
                                                 DTW_mat[i, j-1],
                                                 DTW_mat[i-1, j-1]])
                        DTW_mat[i,j] = cost + np.min(alternatives)
            else: # Optional windowing constraint
                w = max(w, np.abs(n-m))
                for i in range(1, n):
                    for j in range(max(1, i-w), min(m, i+w)):
                        DTW_mat[i,j] = 0   
                for i in range(1, n):
                    for j in range(max(1, i-w), min(m, i+w)):
                        cost = np.linalg.norm(traj[i] - optimal_path[j])
                        alternatives = np.array([DTW_mat[i-1, j],
                                                 DTW_mat[i, j-1],
                                                 DTW_mat[i-1, j-1]])
                        DTW_mat[i,j] = cost + np.min(alternatives)
            
            # Plot DTW lines
            for i in range(1, n, space):
                match = np.argmin(DTW_mat[i])
                ax.plot([traj[i, 0], optimal_path[match, 0]], [traj[i, 1], optimal_path[match, 1]], color='grey',alpha = 0.6,lw = 1.3)
#            plt.show()
            # Finish plot and save
            ax.set_aspect(1)
            ax.set_xlim(self.horiz_lim)
            ax.set_ylim(self.vert_lim)
            plt.xticks(ticks=self.horiz_lim, labels=self.horiz_lab)
            plt.yticks(ticks=self.vert_lim, labels=self.vert_lab)
            
            title = f'DTW vs optimal path for trial {tr}: {DTW_mat[-1, -1]:.2f}'
            fl_name = f'DTW-opt-tr{tr}-goal({goal_x},{goal_y})r={goal_rad}'
            
            if w is not None:
                title = f'{w} windowed ' + title
                fl_name = f'{w}-windowed-' + fl_name
                
            if legend_loc == 'best':
                ax.legend(fontsize = 'small')
            elif legend_loc == 'out':
                ax.legend(bbox_to_anchor=(0, 0), loc="lower left",fontsize = 'medium')
            ax.set_title(title)
    
            for frm in formats:
                fig.savefig(os.path.join(self.fig_path, fl_name+f'.{frm}'), format=frm)
            plt.close(fig)
            DTW_dat.append([tr, goal_x, goal_y, opt_path_size, w, DTW_mat[-1,-1]])
            plt.close(fig)
        df = pd.DataFrame(data=DTW_dat, columns=['trial', 'goal_x', 'goal_y', 'opt_path_size', 'w', 'DTW'])
        df.to_csv(os.path.join(self.fig_path, 'DTW_optimal_path.dat'), na_rep='None', sep="\t", index=False)
        return df
                        

    def calc_DTW(self, trials, w=None, formats=['png'], show_obstacle=True, legend_loc='best'):
        if not hasattr(self, 'grp_data'):
            self.read_pos_file()
        if not hasattr(self, 'vert_lim'):
            self.set_xy_lims()
        # Get data and plot input trajectories
        tr1 = self.grp_data.get_group(trials[0]).drop_duplicates(subset=['time'])
        tr2 = self.grp_data.get_group(trials[1]).drop_duplicates(subset=['time'])
        traj1 = tr1.to_numpy()[:, 2:]
        traj2 = tr2.to_numpy()[:, 2:]
        fig, ax = plt.subplots()    
        ax.plot(traj1[:, 0], traj1[:, 1], color='blue', label=f'trial {trials[0]}', lw=2.5)
        ax.plot(traj2[:, 0], traj2[:, 1], color='red', label=f'trial {trials[1]}', lw=2.5)    
        ax.plot(traj1[0, 0], traj1[0, 1], marker='o', color='green', label='initial position')
        ax.plot(traj1[-1, 0], traj1[-1, 1], marker='o', color='red', label='final position')
        ax.plot(traj2[-1, 0], traj2[-1, 1], marker='o', color='red')    
        ax.set_aspect(1)
        ax.set_xlim(self.horiz_lim)
        ax.set_ylim(self.vert_lim)    
        if show_obstacle:
            add_obstacles(ax, self.env_dict)
        plt.xticks(ticks=self.horiz_lim, labels=self.horiz_lab)
        plt.yticks(ticks=self.vert_lim, labels=self.vert_lab)
        
        # Calculate DTW matrix
        n = len(traj1)
        m = len(traj2)
        init_fill = np.inf  # Arbitrarily high distance value
        DTW_mat = np.full((n, m), init_fill)
        DTW_mat[0,0] = 0
        
        if w is None:
            for i in range(1, n):
                for j in range(1,m):
                    cost = np.linalg.norm(traj1[i] - traj2[j])
                    alternatives = np.array([DTW_mat[i-1, j],
                                             DTW_mat[i, j-1],
                                             DTW_mat[i-1, j-1]])
                    DTW_mat[i,j] = cost + np.min(alternatives)
        else: # Optional windowing constraint
            w = max(w, np.abs(n-m))
            for i in range(1, n):
                for j in range(max(1, i-w), min(m, i+w)):
                    DTW_mat[i,j] = 0   
            for i in range(1, n):
                for j in range(max(1, i-w), min(m, i+w)):
                    cost = np.linalg.norm(traj1[i] - traj2[j])
                    alternatives = np.array([DTW_mat[i-1, j],
                                             DTW_mat[i, j-1],
                                             DTW_mat[i-1, j-1]])
                    DTW_mat[i,j] = cost + np.min(alternatives)
                    
        # This variable defines the spacing between lines drawn from one trajectory to the other.
        # Values which are too low will cause many lines to be drawn, possibly covering the trajectories.
        space = 25
        # Plot DTW lines
        for i in range(1, n, space):
            match = np.argmin(DTW_mat[i])
            ax.plot([traj1[i, 0], traj2[match, 0]], [traj1[i, 1], traj2[match, 1]], color='grey')
        
        # Finish plot and save
        if w is None:
            title = f'DTW for trials {trials[0]} and {trials[1]}: {DTW_mat[-1, -1]:.2f}'
            fl_name = 'DTW-tr{}-tr{}'.format(trials[0], trials[1])
        else:
            title = f'{w} windowed DTW for trials {trials[0]} and {trials[1]}: {DTW_mat[-1, -1]:.2f}'
            fl_name = '{}-windowedDTW-tr{}-tr{}'.format(w, trials[0], trials[1])
        add_goal_zone(ax, self.sim_dict, tr=trials[0], lw=2)
        if legend_loc == 'best':
            ax.legend()
        elif legend_loc == 'out':
            ax.legend(bbox_to_anchor=(0, 0), loc="lower left")
        ax.set_title(title)

        for frm in formats:
            fig.savefig(os.path.join(self.fig_path, fl_name+f'.{frm}'), format=frm)
        plt.close(fig)
        
        # If the DTW measurement is desired instead of the plots, one can access
        # the return values here and pass an empty list in the 'formats' parameter 
        return DTW_mat[-1, -1]


    def plot_occupancy(self, start=1, end=None, buckets=100, interpolation_factor=12, formats=['png'], show_obstacle=True):
        if not hasattr(self, 'grp_data'):
            self.read_pos_file()
        if not hasattr(self, 'vert_lim'):
            self.set_xy_lims()
        if end is None:
            end = self.num_trials
        xdim = np.linspace(self.xmin_position, self.xmax_position, buckets+1)
        ydim = np.linspace(self.ymin_position, self.ymax_position, buckets+1)
        occupancy = self.occupancy.where((start <= self.occupancy['trial']) & (self.occupancy['trial'] <= end))
        
        occ_grid = np.zeros((buckets, buckets))
        
        lastx = None
        lasty = None
        for xi, x in enumerate(xdim):
            for yi, y in enumerate(ydim):
                if lastx is not None and lasty is not None:
                    bucket_sum = occupancy[(lastx <= occupancy['x']) & (occupancy['x'] < x) 
                                              & (lasty <= occupancy['y']) & (occupancy['y'] < y)]
                    
                    # Note that the y index comes first to match trajectory plots
                    occ_grid[yi-1, xi-1] = bucket_sum.time.values.size
                lasty = y
            lastx = x
            lasty = None
        
#        x = np.linspace(self.xmin_position, self.xmax_position, buckets)
#        y = np.linspace(self.ymin_position, self.ymax_position, buckets)
#        X, Y = np.meshgrid(x, y)
#        grid_flat = np.array(occ_grid).flatten()
#        x_flat = X.flatten()
#        y_flat = Y.flatten()
#        x_interp = np.linspace(self.xmin_position, self.xmax_position, buckets * interpolation_factor)
#        y_interp = np.linspace(self.ymin_position, self.ymax_position, buckets * interpolation_factor)
#        X_interp, Y_interp = np.meshgrid(x_interp, y_interp)
#        grid_smooth = griddata((x_flat, y_flat), grid_flat, (X_interp, Y_interp), method='cubic')
        
        
        fig, ax = plt.subplots()
        ax.set_aspect(1)
        ax.pcolormesh(xdim, ydim, occ_grid)
        if start == end:
            title = f'Occupancy for trial {start}'
        else:
            title = f'Occupancy of trials {start}-{end}'
        ax.set_title(title)
        plt.xticks(ticks=self.horiz_lim, labels=self.horiz_lab)
        plt.yticks(ticks=self.vert_lim, labels=self.vert_lab)
        
        if show_obstacle:
            add_obstacles(ax, self.env_dict)
        
        
#        ax.imshow(grid_smooth)
#        add_all_goal_zones(ax, self.sim_dict, c='crimson')
        add_goal_zone(ax, self.sim_dict, tr=1, lw=2)
#        plt.show()
        for frm in formats:
            fig.savefig(os.path.join(self.fig_path, 'trs{}-{}_occ.{}'.format(start,end,frm)), format=frm)
        plt.close(fig)


    def plot_intergoal_occupancy(self, start=1, end=None, buckets=100, formats=['png'], show_obstacle=True):
        if not hasattr(self, 'grp_data'):
            self.read_pos_file()
        if not hasattr(self, 'vert_lim'):
            self.set_xy_lims()
        if end is None:
            end = self.num_trials
        
        self.find_intergoal_traj(start, end) # duplicates may exist, but they seem to be trivial for now

        xdim = np.linspace(self.xmin_position, self.xmax_position, buckets+1)
        ydim = np.linspace(self.ymin_position, self.ymax_position, buckets+1)
        occ_grid = np.zeros((buckets, buckets))
        df = pd.DataFrame({'x': [], 'y': []})
        
        for tr in self.ig_traj.keys():
            if self.ig_traj[tr] is not None:
                x = self.ig_traj[tr]['ig'][:, 0]
                y = self.ig_traj[tr]['ig'][:, 1]
                new_df = pd.DataFrame({'x' : x, 'y' : y})
                df = pd.concat([df, new_df])

        lastx = None
        lasty = None
        for xi, x in enumerate(xdim):
            for yi, y in enumerate(ydim):
                if lastx is not None and lasty is not None:
                    bucket_sum = df[(lastx <= df['x']) & (df['x']< x) 
                                  & (lasty <= df['y']) & (df['y'] < y)]
                    # Note that the y index comes first to match trajectory plots
                    occ_grid[yi-1, xi-1] = bucket_sum.size

                lasty = y
            lastx = x
            lasty = None

        fig, ax = plt.subplots()
        ax.set_aspect(1)
        ax.pcolormesh(xdim, ydim, occ_grid)
        if start == end:
            title = f'IG_occ for trial {start}'
        else:
            title = f'IG_occ of trials {start}-{end}'
        ax.set_title(title)
        plt.xticks(ticks=self.horiz_lim, labels=self.horiz_lab)
        plt.yticks(ticks=self.vert_lim, labels=self.vert_lab)
        
        if show_obstacle:
            add_obstacles(ax, self.env_dict)
        
        add_goal_zone(ax, self.sim_dict, tr=1, lw=2)
#        plt.show()
        for frm in formats:
            fig.savefig(os.path.join(self.fig_path, 'trs{}-{}_ig_occ.{}'.format(start,end,frm)), format=frm)
        plt.close(fig)

         
    def find_intergoal_traj(self, start=1, end=None):
        if not hasattr(self, 'grp_data'):
            self.read_pos_file()
        if hasattr(self, 'ig_traj'):
            return # Might run into problems if one ever runs multiple intergoal plots with different start/ends
        if end is None:
            end = self.num_trials
        
        self.ig_traj = {}
        
        # Get data about goal position and size
        tr_dat = self.trial_data.drop_duplicates(subset=['goal_size1', 'goal_x', 'goal_y'])
        goal1_dat = tr_dat.iloc[0]
        goal2_dat = tr_dat.iloc[1]
        goal1_pos = (goal1_dat['goal_x'], goal1_dat['goal_y'])
        goal1_rad = goal1_dat['goal_size1']
        goal2_pos = (goal2_dat['goal_x'], goal2_dat['goal_y'])
        goal2_rad = goal2_dat['goal_size1']
        
        for tr in self.tr_ids[start-1:end]:
            tmp = self.grp_data.get_group(tr)
            
            # find the intergoal part of the trajectory
            # This is slow, finding a non-iterative method would probably be faster
            ig_start = -1
            ig_end = -1
            for i, row in tmp.iterrows():
                pos = np.array([row.x, row.y])
                if ig_start == -1 and bool(np.linalg.norm(pos - goal1_pos) <= goal1_rad):
                    ig_start = i
                if ig_start != -1 and ig_end == -1 and bool(np.linalg.norm(pos - goal2_pos) <= goal2_rad):
                    ig_end = i
            if ig_start == -1:
#                print(f'First goal zone was never reached for trial {tr}. Continuing...')
                self.ig_traj[tr] = None
                continue
            
            self.ig_traj[tr] = {}
            self.ig_traj[tr]['ig'] = self.pos_xy[ig_start:ig_end] #Intergoal path
            self.ig_traj[tr]['eg1'] = self.pos_xy[tmp.index[0]:ig_start] #Extragoal path 1 (before reaching first goal)
            self.ig_traj[tr]['eg2'] = self.pos_xy[ig_end:tmp.index[-1]] #Extragoal path 2 (after reaching second goal)   
    

    def plot_intergoal_trajectory(self, start, end, formats=['png'], title=False, legend_loc='out', show_obstacle=True):
        if not hasattr(self, 'grp_data'):
            self.read_pos_file()
        if not hasattr(self, 'vert_lim'):
            self.set_xy_lims()

        self.find_intergoal_traj(start, end)
        
        for tr in self.tr_ids[start-1:end]:
            if self.ig_traj[tr] is None:
                print(f'First goal zone was never reached for trial {tr}. Continuing...')
                continue
            
            fig, ax = plt.subplots()
            if title:
                ax.set_title(f"Intergoal trajectory, tr {start} - tr {end}")
            ax.plot(self.ig_traj[tr]['eg1'][:, 0], self.ig_traj[tr]['eg1'][:, 1], color='grey', label='traversed path', lw=2.5)
            ax.plot(self.ig_traj[tr]['eg2'][:, 0], self.ig_traj[tr]['eg2'][:, 1], color='grey', lw=2.5)
            ax.plot(self.ig_traj[tr]['ig'][:, 0], self.ig_traj[tr]['ig'][:, 1], color='blue', label='intergoal path', lw=2.5)
            ax.plot(self.ig_traj[tr]['eg1'][0, 0], self.ig_traj[tr]['eg1'][0, 1], marker='o', color='green', label='initial position')
            ax.plot(self.ig_traj[tr]['eg2'][-1, 0], self.ig_traj[tr]['eg2'][-1, 1], marker='o', color='red', label='final position')
            ax.set_aspect(1)
            ax.set_xlim(self.horiz_lim)
            ax.set_ylim(self.vert_lim)
            
            if show_obstacle:
                add_obstacles(ax, self.env_dict)
            
            plt.xticks(ticks=self.horiz_lim, labels=self.horiz_lab)
            plt.yticks(ticks=self.vert_lim, labels=self.vert_lab)
            
            if not self.hide_goal:
                add_goal_zone(ax, self.sim_dict, tr=tr)
                
            if self.sim_env == 'tmaze':
                add_tmaze(ax, self.env_dict)

            # "best" legend location = 0
            # to draw the legend outside the axes requires bbox
            if legend_loc == 'best':
                ax.legend()
            elif legend_loc == 'out':
                ax.legend(bbox_to_anchor=(0, 0), loc="lower left")
            #else no legend
            
            plt.tight_layout()
            
            for frm in formats:
                fig.savefig(os.path.join(self.fig_path, 'test2INTERGOAL-tr{:d}.{}'.format(tr, frm)), format=frm)
            plt.close(fig)

    
    def _create_trajectory(self, tr, ax, title, show_obstacle, legend_loc, linewidth=2.5, markersize=6.0, titlesize=12, legendsize="small"):
        tmp = self.grp_data.get_group(tr)
        rat_pos = tmp.to_numpy()[:, 2:]
        
        ax.plot(rat_pos[:, 0], rat_pos[:, 1], color='blue', label='traversed path', lw=linewidth, zorder=1)
        ax.scatter(rat_pos[0, 0], rat_pos[0, 1], marker='o', color='green', label='initial position', zorder=3, s=markersize**2)
        ax.scatter(rat_pos[-1, 0], rat_pos[-1, 1], marker='o', color='red', label='final position', zorder=2, s=markersize**2)
        
        ax.set_aspect((self.horiz_lim[1]-self.horiz_lim[0])/(self.vert_lim[1]-self.vert_lim[0]))
        ax.set_xlim(self.horiz_lim)
        ax.set_ylim(self.vert_lim)
        #plt.sca(ax)  # Set the current axes to ax for further plotting

        # This rewrites the spatial labels to start from 0 instead of a negative number. It's easier than a coordinate transform
        ax.set_xticks(ticks=self.horiz_lim, labels=self.horiz_lab)
        ax.set_yticks(ticks=self.vert_lim, labels=self.vert_lab)
        
        if title is not None:
            ax.set_title(title, fontsize=titlesize) 
                
        if show_obstacle:
            add_obstacles(ax, self.env_dict)
        
        if not self.hide_goal:
            add_goal_zone(ax, self.sim_dict, tr=tr)
            
        if self.sim_env == 'tmaze':
            add_tmaze(ax, self.env_dict)

        if legend_loc == 'best':
            ax.legend(fontsize=legendsize)
        elif legend_loc == 'out':
            ax.legend(bbox_to_anchor=(0, 0), loc="lower left", fontsize=legendsize)  
    
    # Note: Must receive a *list* of formats, even if only a single element is contained
    def plot_rat_pos(self, shape=None, subplot_ids=None, formats=["pdf"], title=True, legend_loc='out', show_obstacle=True, return_fig=False):

        print("\tposfile_json: Plotting (line) agent's position ...\n")

        if not hasattr(self, 'grp_data'):
            self.read_pos_file()

        if not hasattr(self, 'vert_lim'):
            self.set_xy_lims()

        if subplot_ids == None:
            figs = []
            for tr in self.tr_ids:
                traj_title = None
                if title:
                    traj_title = f"Trial:{tr}"

                fig, ax = plt.subplots()
                self._create_trajectory(tr, ax, traj_title, show_obstacle, legend_loc)
                fig.tight_layout()
                
                if return_fig:
                    figs.append(fig)
                    continue
                
                for frm in formats:
                    fig.savefig(os.path.join(self.fig_path, f'trajectory-tr{int(tr)}.{frm}'), format=frm) 
                plt.close(fig)
            
            if return_fig:
                return fig    
        else:
            if subplot_ids == 'all':
                row, col = shape[0], shape[1]
                ids = self.tr_ids
            else:
                subplot_ids = np.array(subplot_ids)
                ids = subplot_ids.flatten()
                row, col = subplot_ids.shape
                
            fig, axes = plt.subplots(row, col, figsize=(col * 5, row * 5))
            print(f'Creating a subplot of {row}x{col} dimensions')

            for index, (ax, tr) in enumerate(zip(axes.flatten(), ids)):
                loc = None
                if index == len(ids) - 1:
                    loc = legend_loc
                
                traj_title = None
                if title:
                    traj_title = f"Trial:{tr}"
                
                self._create_trajectory(tr, ax, traj_title, show_obstacle, loc)
            fig.tight_layout()
            
            if return_fig:
                return fig
            
            for frm in formats:
                fig.savefig(os.path.join(self.fig_path, 'trajectories.{}'.format(frm)), format=frm)
            plt.close(fig)

    """
    # Note: Must receive a *list* of formats, even if only a single element is contained
    def plot_rat_pos(self, shape=None, subplot_ids=None, formats=["pdf"], title=True, legend_loc='out', show_obstacle=True):

        print("\tposfile_json: Plotting (line) agent's position ...\n")

        if not hasattr(self, 'grp_data'):
            self.read_pos_file()

        if not hasattr(self, 'vert_lim'):
            self.set_xy_lims()

        if subplot_ids == None:
            for ind, tr in enumerate(self.tr_ids):
                tmp = self.grp_data.get_group(tr)
                rat_pos = tmp.to_numpy()[:, 2:]
                tr_time = tmp.to_numpy()[:, 1] * 1000  # ms
                fig, ax = plt.subplots()
                # if title:
                #     ax.set_title("Trial:{} ,Start: {}ms, End: {}ms\n Duration:{}ms".format(int(tr), int(tr_time[0]), int(tr_time[-1]),
                #                                                             int(tr_time[-1]) - int(tr_time[0])))
                if title:
                     ax.set_title("Trial:{}".format(tr), fontsize=12) 
                
                ax.plot(rat_pos[:, 0], rat_pos[:, 1], color='blue', label='traversed path', lw=2.5)
                ax.plot(rat_pos[0, 0], rat_pos[0, 1], marker='o', color='green', label='initial position')
                ax.plot(rat_pos[-1, 0], rat_pos[-1, 1], marker='o', color='red', label='final position')
                
                ax.set_aspect((self.horiz_lim[1]-self.horiz_lim[0])/(self.vert_lim[1]-self.vert_lim[0]))

                if show_obstacle:
                    add_obstacles(ax, self.env_dict)
                

                ax.set_xlim(self.horiz_lim)
                ax.set_ylim(self.vert_lim)
                plt.sca(ax)  # Set the current axes to ax for further plotting

                # This rewrites the spatial labels to start from 0 instead of a negative number. It's easier than a coordinate transform
                plt.xticks(ticks=self.horiz_lim, labels=self.horiz_lab)
                plt.yticks(ticks=self.vert_lim, labels=self.vert_lab)
                
                if not self.hide_goal:
                    add_goal_zone(ax, self.sim_dict, tr=tr)
                    
                if self.sim_env == 'tmaze':
                    add_tmaze(ax, self.env_dict)

                # "best" legend location = 0
                # to draw the legend outside the axes requires bbox
                if legend_loc == 'best':
                    ax.legend(fontsize='small')
                elif legend_loc == 'out':
                    ax.legend(bbox_to_anchor=(0, 0), loc="lower left", fontsize='medium')
                
                
                plt.tight_layout()
                
                for frm in formats:
                    fig.savefig(os.path.join(self.fig_path, 'trajectory-tr{:d}.{}'.format( tr, frm)), format=frm)
                plt.close(fig)

        if subplot_ids == "all":
            row = shape[0]
            col = shape[1]
            print(f'Creating a subplot of {row}x{col} dimensions')
            
            fig_height = row * 10
            fig_width = col * 10
            fig, axes = plt.subplots(row, col, figsize=(fig_width, fig_height))
            for ax, tr in zip(axes.flatten(), self.tr_ids):
                tmp = self.grp_data.get_group(tr)
                rat_pos = tmp.to_numpy()[:, 2:]
                tr_time = tmp.to_numpy()[:, 1] * 1000  # ms

                # if title:
                #     ax.set_title("Trial:{} ,Start: {}ms, End: {}ms\n Duration:{}ms".format(int(tr), int(tr_time[0]), int(tr_time[-1]),
                #                                                             int(tr_time[-1]) - int(tr_time[0])))
                if title:
                     ax.set_title("Trial:{}".format(tr), fontsize=20) 

                ax.plot(rat_pos[:, 0], rat_pos[:, 1], label=f'Trajectory', lw=2.5)
                ax.plot(rat_pos[0, 0], rat_pos[0, 1], marker='o', color='green')
                ax.plot(rat_pos[-1, 0], rat_pos[-1, 1], marker='o', color='red')

                if show_obstacle:
                    add_obstacles(ax, self.env_dict)


                ax.set_xlim(self.horiz_lim)  # Set x-axis limit
                ax.set_ylim(self.vert_lim)   # Set y-axis limit
                plt.sca(ax)  # Set the current axes to ax for further plotting

                plt.xticks(ticks=self.horiz_lim, labels=self.horiz_lab)
                plt.yticks(ticks=self.vert_lim, labels=self.vert_lab)

                if not self.hide_goal:
                    add_goal_zone(ax, self.sim_dict, tr=tr)

                if self.sim_env == 'tmaze':
                    add_tmaze(ax, self.env_dict)

        elif isinstance(subplot_ids, list):
            self.tr_ids = subplot_ids
            row = shape[0]
            col = shape[1]
            print(f'Creating a subplot of {row}x{col} dimensions')
            
            fig_height = row * 5
            fig_width = col * 5
            fig, axes = plt.subplots(row, col, figsize=(fig_width, fig_height))

            for ax, tr in zip(axes.flatten(), self.tr_ids):
                tmp = self.grp_data.get_group(tr)
                rat_pos = tmp.to_numpy()[:, 2:]

                if title:
                     ax.set_title("Trial:{}".format(tr), fontsize=25) 

                ax.plot(rat_pos[:, 0], rat_pos[:, 1], label='traversed path', lw=5)
                ax.plot(rat_pos[0, 0], rat_pos[0, 1], marker='o',markersize=10, color='green',label='initial position')
                ax.plot(rat_pos[-1, 0], rat_pos[-1, 1], marker='o',markersize=10, color='red',label='final position')

                if show_obstacle:
                    add_obstacles(ax, self.env_dict)
                
                ax.set_xlim(self.horiz_lim)  # Set x-axis limit
                ax.set_ylim(self.vert_lim)   # Set y-axis limit
                ax.set_aspect((self.horiz_lim[1]-self.horiz_lim[0])/(self.vert_lim[1]-self.vert_lim[0]))
                plt.sca(ax)  # Set the current axes to ax for further plotting
                
                plt.xticks(ticks=self.horiz_lim, labels=self.horiz_lab, fontsize = 20)
                plt.yticks(ticks=self.vert_lim, labels=self.vert_lab, fontsize = 20)
                
                if not self.hide_goal:
                    add_goal_zone(ax, self.sim_dict, tr=tr)

                if self.sim_env == 'tmaze':
                    add_tmaze(ax, self.env_dict)

        if legend_loc == 'best':
            ax.legend(fontsize='small')
        elif legend_loc == 'out':
            ax.legend(bbox_to_anchor=(0.5, 0), loc="lower left", fontsize='medium')

        plt.tight_layout()
        for frm in formats:
            # fig.savefig(os.path.join(self.fig_path, f'ratpos-{fl_suffix}-all.{frm}'), format=frm)
            fig.savefig(os.path.join(self.fig_path, 'trajectories.{}'.format(frm)), format=frm)
        plt.close(fig)
    """

    def plot_rat_pos_arrow(self, fl_suffix='arrow', frm='pdf'):
        """ Plotting agent's position using arrows to have some indication
        of movement speed.

        Parameters
        ----------
        fl_suffix : str, optional
            the string, which will be added to the end of the file.
            It can, e.g., be used to distinguish outcome of different simulations.
            The default is 'line'.
        frm : str, optional
            The format of the output figure. The default is 'pdf'.

        Returns
        -------
        None.
        """
        print("\tposfile_json: Plotting (arrow) agent's position ...\n")
        if not hasattr(self, 'pos_data'):
            self.read_pos_file()

        if not hasattr(self, 'vert_lim'):
            self.set_xy_lims()

        for ind, p_data in enumerate(self.pos_data):
            rat_pos = np.array(p_data)
            fig, ax = plt.subplots()
            ax.quiver(rat_pos[:-1, 0], rat_pos[:-1, 1], rat_pos[1:, 0] - rat_pos[:-1, 0],
                      rat_pos[1:, 1] - rat_pos[:-1, 1], scale_units='xy', angles='xy', scale=1)
            ax.plot(rat_pos[0, 0], rat_pos[0, 1], marker='o', color='green', label='initial position')
            ax.plot(rat_pos[-1, 0], rat_pos[-1, 1], marker='o', color='red', label='final position')
            ax.set_xlabel('x (a.u.)')
            ax.set_ylabel('y (a.u.)')
            ax.set_xlim(self.horiz_lim)
            ax.set_ylim(self.vert_lim)
            ax.legend()
            fig.savefig(os.path.join(self.fig_path, 'ratpos-{:s}-tr{:d}.{}'.format(fl_suffix, ind + 1, frm)),
                        format=frm)
            plt.close(fig)


    def plot_pos_action(self, fl_suffix='pos-action', frm='pdf', path_dic={'data_path': None, 'filename': None}):
        print("\tposfile_json: Plotting agent's position and action vs. time ...\n")
        if not hasattr(self, 'pos_data'):
            self.read_pos_file()

        if not hasattr(self, 'vert_lim'):
            self.set_xy_lims()

        st_time = 0.0
        sim_res = 0.1
        spk_obj = SpikefileNest(path_dic['data_path'], path_dic['filename'], self.file_path)
        spk_obj.calc_avg_fr()
        for ind, p_data in enumerate(self.pos_data):
            rat_pos = np.array(p_data)
            time_vec = np.arange(st_time, st_time + rat_pos.shape[0], 1) * sim_res
            fr = spk_obj.fr_vec[:, (spk_obj.hist_edges >= time_vec[0]) & (spk_obj.hist_edges < time_vec[-1])]
            time_hist = spk_obj.hist_edges[(spk_obj.hist_edges >= time_vec[0]) & (spk_obj.hist_edges < time_vec[-1])]
            fig, ax = plt.subplot_ids(nrows=2, ncols=1, sharex=True)
            neuron_ids = np.arange(spk_obj.neuron_ids.min(), spk_obj.neuron_ids.max() + 1)
            im = ax[0].pcolor(time_hist, neuron_ids, fr, edgecolors='none')
            ax[0].set_ylabel('Neuron IDs')
            ax[1].plot(time_vec, rat_pos[:, 0], color='red', label='x')
            ax[1].plot(time_vec, rat_pos[:, 1], color='blue', label='y')
            ax[1].set_xlabel('Time (ms)')
            ax[1].set_ylabel('Coordinate (a.u.)')
            ax[1].set_ylim(self.vert_lim)
            ax[1].legend()
            fig.subplot_ids_adjust(right=0.8)
            cbar_ax = fig.add_axes([0.85, 0.15, 0.05, 0.7])
            plt.colorbar(im, cax=cbar_ax)
            fig.savefig(os.path.join(self.fig_path, 'ratpos+fr-{:s}-tr{:d}.{}'.format(fl_suffix, ind + 1, frm)),
                        format=frm)
            plt.close(fig)
            st_time = st_time + rat_pos.shape[0]


    def plot_dir_dist(self, fl_suffix='phase_dist', frm='pdf'):
        """ Plotting the distribution of action vectors including zeros.

        Parameters
        ----------
        fl_suffix : str, optional
            the string, which will be added to the end of the file.
            It can, e.g., be used to distinguish outcome of different simulations.
            The default is 'line'.
        frm : str, optional
            The format of the output figure. The default is 'pdf'.

        Returns
        -------
        None.

        """
        print("\tposfile_json: Plotting the distribution of agent's movement direction ...\n")
        for ind, p_data in enumerate(self.pos_data):
            rat_pos = np.array(p_data)
            x_vecs = np.diff(rat_pos[:, 0])
            y_vecs = np.diff(rat_pos[:, 1])
            phases = np.arctan2(x_vecs, y_vecs) / np.pi * 180
            hist_edges = np.arange(-180, 180, 1)
            hist_edges_phase = (hist_edges[:-1] + hist_edges[1:]) / 2
            hist_vals_phase = np.histogram(phases, hist_edges, density=True)[0]
            fig, ax = plt.subplots()
            ax.bar(hist_edges_phase, hist_vals_phase)
            ax.set_xlabel('Movement direction (degree)')
            ax.set_ylabel('Probability')
            fig.savefig(os.path.join(self.fig_path, 'ratmovvec-{:s}-tr{:d}.{}'.format(fl_suffix, ind + 1, frm)),
                        format=frm)
            plt.close(fig)


    def plot_dir_dist_nonzero(self, fl_suffix='phase_dist', frm='pdf'):
        """ Plotting the distribution of action vectors that are nonzeros.
        
        Parameters
        ----------
        fl_suffix : str, optional
            the string, which will be added to the end of the file.
            It can, e.g., be used to distinguish outcome of different simulations.
            The default is 'line'.
        frm : str, optional
            The format of the output figure. The default is 'pdf'.

        Returns
        -------
        None.

        """
        for ind, p_data in enumerate(self.pos_data):
            rat_pos = np.array(p_data)
            x_vecs = np.diff(rat_pos[:, 0])
            y_vecs = np.diff(rat_pos[:, 1])
            phases = np.arctan2(x_vecs[(x_vecs != 0) & (y_vecs != 0)],
                                y_vecs[(x_vecs != 0) & (y_vecs != 0)]) / np.pi * 180
            hist_edges = np.arange(-180, 180, 1)
            hist_edges_phase = (hist_edges[:-1] + hist_edges[1:]) / 2
            hist_vals_phase = np.histogram(phases, hist_edges, density=True)[0]
            fig, ax = plt.subplots()
            ax.bar(hist_edges_phase, hist_vals_phase)
            ax.set_xlabel('Movement direction (degree)')
            ax.set_ylabel('Probability')
            fig.savefig(os.path.join(self.fig_path, 'ratmovvec-{:s}-tr{:d}.{}'.format(fl_suffix, ind + 1, frm)),
                        format=frm)
            plt.close(fig)
