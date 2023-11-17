#!/usr/bin/env python3

import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import json
#from analysis import SpikefileNest
from analysis import PositionFile as pos
from .PlotHelper import read_trials_params, tr_reward


class BehavioralPerformance():
    """ Computes some measures about the performance of the agent.
    """

    def __init__(self, path_dict={'nest_data_path': '', 'param_path': ''},
                 flname_dict={'tr_time_pos': '',
                              'param_file': {'sim': '',
                                             'net': ''}},
                 fig_path='', rec_all_beh_data=True,
                 beh_data_flname='complete_beh_data.dat',
                 dtw_opt_flname='DTW_optimal_path.dat',
                 reset_summary_file=False,
                 perf_params=None):
        with open(os.path.join(path_dict['param_path'],
                               flname_dict['param_file']['sim'])) as par_f:
            self.sim_params = json.load(par_f)

        with open(os.path.join(path_dict['param_path'],
                               flname_dict['param_file']['net'])) as par_f:
            self.net_params = json.load(par_f)
        with open(os.path.join(path_dict['param_path'],
                               flname_dict['param_file']['env'])) as par_f:
            self.env_params = json.load(par_f)

        self.data = pd.read_csv(os.path.join(path_dict['nest_data_path'],
                                             flname_dict['tr_time_pos']),
                                sep='\t')
        self.fig_path = fig_path
        self.perf_params = perf_params        
        
        if rec_all_beh_data:
            master_rng_seed = str(self.sim_params['master_rng_seed'])
            data_dir = self.sim_params['data_path']
            main_data_dir = os.path.join(*data_dir.split('/')[0:-1])
            fig_dir = os.path.join(main_data_dir, 'fig-' + master_rng_seed)
            beh_data_flpath = os.path.join(fig_dir, beh_data_flname)
            print('\n writing summary data in {}'.format(beh_data_flpath))
            file_exists = os.path.exists(beh_data_flpath)
            if file_exists and reset_summary_file:
                os.remove(beh_data_flpath)
                file_exists = False

            self.log_file = open(beh_data_flpath, 'a')  # creates the text file
            if not file_exists:
                self.write_header()
        self.trials_params = read_trials_params(self.sim_params)
        self.group_data()
        if self.sim_params['max_num_trs'] > self.num_trials:
            print('\nInsufficient number of trials ...\n')
        elif self.sim_params['max_num_trs'] < self.num_trials:
            self.num_trials = self.sim_params['max_num_trs']
            self.tr_ids = np.arange(1, self.num_trials + 1)
            
        self.trial = np.zeros(self.num_trials)
        self.traj_length = np.zeros(self.num_trials)
        self.tr_duration = np.zeros(self.num_trials)
        self.reward_rad = np.zeros(self.num_trials)
        self.prox = np.zeros(self.num_trials)
        for i, tr in enumerate(self.tr_ids):
            tmp = self.grp_data.get_group(tr).to_numpy()[:, 1:]
            self.trial[i] = tr
            self.tr_duration[i] = (tmp[-1, 0] - tmp[0, 0]) * 1000
            self.traj_length[i] = np.sum(np.sqrt(np.diff(tmp[:, 1]) ** 2 + np.diff(tmp[:, 2]) ** 2))
            tr_reward_dict,dummy = tr_reward(tr,self.trials_params)
            self.reward_rad[i] = tr_reward_dict['goal_size1']
            self.prox[i] = self.calc_prox(tmp, tr_reward_dict)
        
        dtw_opt_flpath = os.path.join(fig_dir, dtw_opt_flname)
        if 'DTW_opt' in self.perf_params:
            if os.path.exists(dtw_opt_flpath):
                df = pd.read_csv(dtw_opt_flpath, sep='\t')
                self.DTW_opt = df['DTW'].to_numpy()
            else:
                print('DTW file not found. Calculating DTW...')
                pos_obj = pos.PositionFile(data_path=self.sim_params['data_path'], filename='locs_time.dat', fig_path=self.fig_path)
                pos_obj.read_pos_file()
                self.DTW_opt = pos_obj.calc_DTW_optimal(formats=[])['DTW'].to_numpy()
        else:
            self.DTW_opt = None
            
        self.param_dict = {
            'seed' : self.sim_params['master_rng_seed'],
            'trial' : self.trial,
            'p_ncols' : self.net_params['place']['cells_prop']['p_ncols'],
            'p_sigma' : self.net_params['place']['cells_prop']['p_row_sigma'],
            'A_plus' : self.net_params['place']['syn_params']['A_plus'],
            'A_minus' : self.net_params['place']['syn_params']['A_minus'],
            'p_max_fr' : self.net_params['place']['cells_prop']['max_fr'],
            'tr_duration' : self.tr_duration,
            'traj_length' : self.traj_length,
            'proximity' : self.prox,
            'DTW_opt' : self.DTW_opt,
            'goal_size1' : list(self.trials_params["goal_size1"]),
        }
        
    def calc_prox(self, tr_group_dat, tr_reward_dict):
        
        obs_dict = self.env_params["environment"]["obstacles"]
        obstacle_list = []
        goal_center = (tr_reward_dict['goal_x'], tr_reward_dict['goal_y'])
        if obs_dict["flag"]:
            for center, vert, horiz in zip(obs_dict["centers"], obs_dict["vert_lengths"], obs_dict["horiz_lengths"]):
                delta_y = vert / 2.   # Get the length and width 
                delta_x = horiz / 2.  # as distances from the center point
                ll = (center[0] - delta_x, center[1] - delta_y) # lower left
                lr = (center[0] + delta_x, center[1] - delta_y) # lower right
                ur = (center[0] + delta_x, center[1] + delta_y) # upper right
                ul = (center[0] - delta_x, center[1] + delta_y) # upper left
                # Note that the list of points needs to be given IN ORDER!
                # Otherwise, the diagonals of the rectangle will be treated as the obstacle borders
                obstacle_list.append([ll, lr, ur, ul])
        
        prox_arr = np.zeros(len(tr_group_dat))
        for i_r, row in enumerate(tr_group_dat):
            pos = (row[1], row[2])
            for obs in obstacle_list:
                for i_o, point in enumerate(obs):
                    obs_segment = (obs[i_o], obs[i_o - 1])
                    if self._intersect(obs_segment[0], obs_segment[1], pos, goal_center):
                        prox_arr[i_r] = np.nan
            if not np.isnan(prox_arr[i_r]):
                prox_arr[i_r] = np.linalg.norm(row[1:] - goal_center) - tr_reward_dict['goal_size1']
                
        else:
            prox_arr = np.linalg.norm(tr_group_dat[:, 1:] - goal_center, axis=1) - tr_reward_dict['goal_size1']
        return np.nanmin(prox_arr)
    

    
    #Checks if three given points are arranged in a counter-clockwise order. This is used for collision detection.
    #https://bryceboe.com/2006/10/23/line-segment-intersection-algorithm/
    @staticmethod
    def _ccw(A, B, C):
        return (C[1]-A[1])*(B[0]-A[0]) > (B[1]-A[1])*(C[0]-A[0])
    @staticmethod
    def _intersect(A, B, C, D):
        return (BehavioralPerformance._ccw(A, C, D) != BehavioralPerformance._ccw(B, C, D) and
                BehavioralPerformance._ccw(A, B, C) != BehavioralPerformance._ccw(A, B, D))
    

    def group_data(self):
        """ Grouping the data by trials in a pandas data frame format.
        """
        self.grp_data = self.data.groupby(by='trial')
        self.num_trials = self.grp_data.ngroups
        self.tr_ids = list(self.grp_data.groups.keys())

    def get_performance(self):
        """ Computing the performance of the agent as trial duration and
        trajectory length as a function of trials.
        """        
        for i, tr in enumerate(self.tr_ids):
            if hasattr(self, 'log_file'):
                self.write_data(tr, i)

        if hasattr(self, 'log_file'):
            self.log_file.close()

    def plot_performance(self, perf_plots=['tr_duration', 'traj_length', 'DTW_opt'], fl_suffix='', frm='pdf'):
        """ Plotting the computed performance.
        
        Parameters
        ----------
        perf_plots : list
            list of measures which should be plotted. defaults to every possible
            measure. Note that DTW takes more time to calculate than other measures.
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
        if not hasattr(self, 'tr_duration'):
            self.get_performance()

        fig, ax = plt.subplots(nrows=len(perf_plots), ncols=1, sharex=True)
        
        for i, plot in enumerate(perf_plots):
            if plot not in self.perf_params:
                raise ValueError(f'{plot} passed as parameter to plotting function without being calculated. Ensure all desired plots are also given in perf_params.')
            if plot=='tr_duration':
                ax[i].bar(self.tr_ids, self.tr_duration)
                ax[i].set_ylabel('Trial duration (ms)')
            elif plot=='traj_length':
                ax[i].bar(self.tr_ids, self.traj_length)
                ax[i].set_ylabel('Trajectory length (a.u.)')
            elif plot=='DTW_opt':
                ax[i].bar(self.tr_ids, self.DTW_opt)
                ax[i].set_ylabel('DTW vs optimal path (a.u.)')
        
        ax[-1].set_xlabel('Trial #')
        plt.tight_layout()
        fig.savefig(os.path.join(self.fig_path,
                                 'behavior_performance{}.{}'.format(fl_suffix, frm)),
                    format=frm)
        plt.close(fig)

    def write_data(self, tr, i):
        """ Writing/appending the performance data and the parameters that were used 
        for the related simulation in a file.

        Parameters
        ----------
        tr : int
            The trial number.
        i : int
            The index of the trial number.

        Returns
        -------
        None.

        """
        for param in self.perf_params:
            # This try/except handles both lists and single value items
            try:
                self.log_file.write('{}\t'.format(self.param_dict[param][i]))
            except TypeError:
                self.log_file.write('{}\t'.format(self.param_dict[param]))
            
        self.log_file.write('\n')
    def write_header(self):
        """ Writing the header of the performance data file.
        """
        for param in self.perf_params:
            self.log_file.write('{}\t'.format(param))
        self.log_file.write('\n')
