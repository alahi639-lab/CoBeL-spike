#!/usr/bin/env python3

import sys
import os
import json 
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation

from .SpikefileNest import SpikefileNest
from .Weight import Weight
from .PositionFileAdapter import PositionFileAdapter

class MultipleAnalysis():
    """
    Generates an animation for firing rates, agent's location and weights.

    Parameters
    ----------
    path_dict: Dictionary
        next_data_path: String
            The path of the spikefile.
        other_data_path: String
            The path of the positionfile.
    flname_dict: Dictionary
        The filenames of the following files:

        place: String
        action: String
        loc: String
        weight: String
        dopamine: String
    fig_path: String
    """

    def __init__(self, path_dict={'nest_data_path': '', 'other_data_path': ''},
                 flname_dict={'place': '', 'action': '', 'loc': '',
                              'weight': '', 'dopamine': ''},
                 fig_path=None):

        self.read_sim_data(data_path='../openfield', sim_file='sim_params.json')
        self.weight = Weight(data_path=path_dict['nest_data_path'],
                             filename=flname_dict['weight'],
                             fig_path=fig_path)
        self.action = SpikefileNest(path_dict['nest_data_path'],
                                     flname_dict['action'],
                                     fig_path=fig_path)
        self.place = SpikefileNest(path_dict['nest_data_path'],
                                    flname_dict['place'],
                                    fig_path=fig_path)
        try: 
            self.dopamine = SpikefileNest(path_dict['nest_data_path'],
                                           flname_dict['dopamine'])
        except ValueError:
            print("No dopamine file")
        self.pos = PositionFileAdapter(path_dict['other_data_path'],
                                   flname_dict['loc'],
                                   fig_path=fig_path)
        self.fig_path = fig_path
        self.max_num_anims_per_session = 5
        self.action.calc_avg_fr()
        self.place.calc_avg_fr()
        self.weight.read_files()
        self.pos.read_pos_file()

    def read_sim_data(self,data_path='../openfield', 
                      sim_file ='sim_params.json'):
        self.sim_file_path = os.path.join(data_path, sim_file)
        with open(self.sim_file_path, "r") as f:
            self.sim_dict = json.load(f)
        # with open(sim_file, 'r') as fl:
        #     net_dict = json.load(fl)
        self.sim_env = self.sim_dict['sim_env']
        self.env_limit_dic = self.sim_dict['environment'][self.sim_env]
        if self.sim_env == 'openfield':
            self.xmin_position = float(self.env_limit_dic['xmin_position'])
            self.xmax_position = float(self.env_limit_dic['xmax_position'])
            self.ymin_position = float(self.env_limit_dic['ymin_position'])
            self.ymax_position = float(self.env_limit_dic['ymax_position'])
            self.opn_fld_xlim = np.array([self.xmin_position,self.xmax_position])
            self.opn_fld_ylim = np.array([self.ymin_position,self.ymax_position])    
            self.hide_goal = self.sim_dict['goal']['hide_goal']
            self.reward_recep_field = self.sim_dict['goal']['reward_recep_field']
            self.goal_x = self.sim_dict['goal']['x_position']
            self.goal_y = self.sim_dict['goal']['y_position']   
        else:
            print("environment {} undefined".format(self.sim_env))
        self.opn_fld_xlim=np.array([self.xmin_position,self.xmax_position])
        self.opn_fld_ylim=np.array([self.ymin_position,self.ymax_position])
        self.hide_goal=  self.sim_dict['goal']['hide_goal']
        self.reward_recep_field = self.sim_dict['goal']['reward_recep_field']
        self.goal_x = self.sim_dict['goal']['x_position']
        self.goal_y = self.sim_dict['goal']['y_position']      
    def vector_border(self):
        cl = "k"
        lw_ = 2
        ls = 'solid'
        self.ax[1,0].vlines(self.weight.place_locs[:, 0].min(),
                            self.weight.place_locs[:, 1].min(),
                            self.weight.place_locs[:, 1].max(),
                            color=cl,
                            lw=lw_,
                            linestyle = ls)
        self.ax[1,0].vlines(self.weight.place_locs[:, 0].max(),
                            self.weight.place_locs[:, 1].min(),
                            self.weight.place_locs[:, 1].max(),
                            color=cl,
                            lw=lw_,
                            linestyle = ls)
        self.ax[1,0].hlines(self.weight.place_locs[:, 1].min(),
                            self.weight.place_locs[:, 0].min(),
                            self.weight.place_locs[:, 0].max(),
                            color=cl,
                            lw=lw_,
                            linestyle = ls)
        self.ax[1,0].hlines(self.weight.place_locs[:, 1].max(),
                            self.weight.place_locs[:, 0].min(),
                            self.weight.place_locs[:, 0].max(),
                            color=cl,
                            lw=lw_,
                            linestyle = ls)
    def __anim_init(self):
        """ Initialization function for the 'animation' module of 'matplotlib'
        """
        st_time = self.time_bins[0]
        self.ax[0, 0].set_title('trajectory')
        self.ax[0, 1].set_title('action selection neurons')
        self.ax[1, 0].set_title('vector field')
        self.ax[1, 1].set_title('place/grid cells')
        self.ax[0, 0].set_xlim((self.weight.place_locs[:, 0].min()-.5,
                                self.weight.place_locs[:, 0].max()+.5))
        self.ax[0, 0].set_ylim((self.weight.place_locs[:, 1].min()-.5,
                                self.weight.place_locs[:, 1].max()+.5))
        self.ax[1, 0].set_xlim((self.weight.place_locs[:, 0].min()-.5,
                                self.weight.place_locs[:, 0].max()+.5))
        self.ax[1, 0].set_ylim((self.weight.place_locs[:, 1].min()-.5,
                                self.weight.place_locs[:, 1].max()+.5))
        self.dot_pos, = self.ax[0, 0].plot(self.pos.pos_xy[0, 0],
                                        self.pos.pos_xy[0, 1],
                                        color='blue', marker='o')
        self.line_pos, =  self.ax[0, 0].plot(self.pos.pos_xy[0, 0],
                                            self.pos.pos_xy[0, 1],
                                            color='blue', linestyle='-')
        weight_field = self.weight.vector_field(time = st_time)
        self.vec_field = self.ax[1, 0].quiver(self.weight.place_locs[:, 0],
                                            self.weight.place_locs[:, 1],
                                            weight_field[0, :],
                                            weight_field[1, :],
                                            scale_units='xy',
                                            angles='xy',
                                            scale=.2)
        border_flag = True
        if border_flag == True:
            self.vector_border()
        self.ax[0, 0].hlines(self.opn_fld_ylim[0],self.opn_fld_xlim[0],self.opn_fld_xlim[1],
                        color='dimgray', label='environment', linestyle=':')
        self.ax[0, 0].hlines(self.opn_fld_ylim[1],self.opn_fld_xlim[0],self.opn_fld_xlim[1],
                        color='dimgray', linestyle=':')
        self.ax[0, 0].vlines(self.opn_fld_xlim[0],self.opn_fld_ylim[0],self.opn_fld_ylim[1],
                        color='dimgray', linestyle=':')
        self.ax[0, 0].vlines(self.opn_fld_xlim[1],self.opn_fld_ylim[0],self.opn_fld_ylim[1],
                        color='dimgray', linestyle=':')
        fr_range = (self.action.fr_vec_smth.min(), self.action.fr_vec_smth.max())
        fr_mat = self.action.fr_vec_smth[:, (self.action.hist_edges>=st_time) & \
                                            (self.action.hist_edges<st_time+self.frame_dur_fr)]
        time_vec = self.action.hist_edges[(self.action.hist_edges>=st_time) & \
                                            (self.action.hist_edges<st_time+self.frame_dur_fr)]
        time_vec -= st_time
        neuron_ids = np.arange(self.action.neuron_ids.min(),
                                self.action.neuron_ids.max()+1)
        self.action_pcolor = self.ax[0, 1].pcolormesh(time_vec, 
                                                      neuron_ids, 
                                                      fr_mat,
                                                      edgecolors=None,
                                                      vmin=fr_range[0],
                                                      vmax=fr_range[1],
                                                      shading='auto')
        plt.colorbar(self.action_pcolor, ax=self.ax[0, 1])
        fr_range = (self.place.fr_vec_smth.min(), self.place.fr_vec_smth.max())
        fr_mat = self.place.fr_vec_smth[:, (self.place.hist_edges>=st_time) & \
                                            (self.place.hist_edges<st_time+self.frame_dur_fr)]
        time_vec = self.place.hist_edges[(self.place.hist_edges>=st_time) & \
                                            (self.place.hist_edges<st_time+self.frame_dur_fr)]
        time_vec -= st_time
        neuron_ids = np.arange(self.place.neuron_ids.min(),
                                self.place.neuron_ids.max()+1)
        self.place_pcolor = self.ax[1, 1].pcolormesh(time_vec, 
                                                     neuron_ids, 
                                                     fr_mat,
                                                     edgecolors=None,
                                                     vmin=fr_range[0],
                                                     vmax=fr_range[1],
                                                     shading='auto')
        plt.colorbar(self.place_pcolor, ax=self.ax[1, 1])
        if self.sim_dict['goal']['hide_goal']==False:
            reward_zone = plt.Circle((self.sim_dict['goal']['x_position'], 
                                          self.sim_dict['goal']['y_position']),
                                          self.sim_dict['goal']['reward_recep_field'], 
                                          color='r',
                                          alpha=0.1,
                                          label='reward zone')
            self.ax[0, 0].add_patch(reward_zone)
        plt.tight_layout()
    def __update(self, cnt):
        """ update function for the 'animation' module of 'matplotlib'
        
        Parameter
        ----------
        cnt : int
            The iterator (implicitly) provided by the 'animation' method
            of the 'matplotlib'.
            
        Returns
        -------
        Outputs of the plot, pcolor and etc.
        """
        sys.stdout.write('\r{:.1f}%'.format(cnt/self.nframes*100))
        sys.stdout.flush()
        T = self.time_bins[cnt]
        self.fig.suptitle('Time = {} ms'.format(T))
        if (cnt == 0) | (cnt==self.nframes-1):
            weight_field = self.weight.vector_field(time = T)
            self.vec_field.set_UVC(weight_field[0, :],
                                   weight_field[1, :])
            self.ax[1, 0].set_title('Vector field, update at {} ms'.format(T))
            
        self.dot_pos.set_data(self.pos.pos_xy[abs(self.pos.pos_time-T)<1e-2, 0],
                              self.pos.pos_xy[abs(self.pos.pos_time-T)<1e-2, 1])
        if cnt != 0:
            self.line_pos.set_data(self.pos.pos_xy[(self.pos.pos_time <= T) &
                                                   (self.pos.pos_time >= self.time_bins[0]), 0],
                                   self.pos.pos_xy[(self.pos.pos_time <= T) &
                                                   (self.pos.pos_time >= self.time_bins[0]), 1])
            if (T-self.time_bins[0])>self.frame_dur_fr:
                fr_mat = self.action.fr_vec_smth[:, (self.action.hist_edges >= T-self.frame_dur_fr) & \
                                                      (self.action.hist_edges < T)]
                self.action_pcolor.set_array(fr_mat.ravel())
                fr_mat = self.place.fr_vec_smth[:, (self.place.hist_edges >= T-self.frame_dur_fr) & \
                                                    (self.place.hist_edges < T)]
                self.place_pcolor.set_array(fr_mat.ravel())
                
        return self.line_pos, self.dot_pos, self.vec_field, self.action_pcolor, self.place_pcolor

    def __animate(self, frame_dur=50, mov_st_time=0, mov_end_time=10e3,
                frame_dur_fr=500, bin_size=1, fl_suffix=''):
        """ helper method to create the animation by calling
        '__anim_init' and '__update' method.

        Parameters
        ----------
        frame_dur : float, optional
            duration of a frame in ms. The default is 50.
        mov_st_time : float, optional
            starting time point of movie in ms. The default is 0.
        mov_end_time : float, optional
            last time point of the movie in ms. The default is 10e3.
        frame_dur_fr : float, optional
            determines how long into the past (in ms) the time-resolved
            firing rate should be computed. The default is 500.
        bin_size : float, optional
            bin width (in ms) for computing the time-resolved firing rate.
            The default is 1.
        fl_suffix : str, optional
            the string, which will be added to the end of the file.
            It can, e.g., be used to distinguish outcome of different simulations.
            The default is ''.

        Returns
        -------
        None.

        """
        self.frame_dur = frame_dur
        self.frame_dur_fr = frame_dur_fr
        Writer = animation.writers['ffmpeg']
        writer = Writer(fps=15, metadata=dict(artist='Nejad'), bitrate=1800)
        self.time_bins = np.hstack((np.arange(mov_st_time, mov_end_time, frame_dur),
                                    mov_end_time))
        self.nframes = self.time_bins.size
        self.fig, self.ax = plt.subplots(nrows=2, ncols=2)
        self.__anim_init()
        anim = animation.FuncAnimation(self.fig, self.__update,
                                       frames=self.nframes, interval=50,
                                       blit=False, repeat=False)
        anim.save(os.path.join(self.fig_path, 'pos-vecfield-frs-{}.mp4'.format(fl_suffix)),
                  writer=writer)
        plt.close(self.fig)

    def animate_tr_by_tr_DA(self, frame_dur=100):
        """ create animation based on the time stamps (separating the trials)        
            derived from the spiking data of the dopamine neurons.
        Parameters
        ----------
        frame_dur : float, optional
            duration of individual frames in ms. The default is 100.

        Returns
        -------
        None.

        """
        self.dopamine._read_spike_files()
        dop_spks = self.dopamine.spk_data.get_group(0).time.values
        ids = np.hstack((np.where(np.abs(np.diff(dop_spks)-0.1)>1e-2)[0], -1))
        reward_times_end = np.hstack((dop_spks[ids], self.pos.pos_time[-1]))
        reward_times_st  = np.hstack((0, dop_spks[ids]))
        for idx, ts in enumerate(reward_times_st):
            print('\nRendering animation for trial #{} distinguished by DA spike times'.format(idx+1))
            self.__animate(frame_dur=frame_dur, mov_st_time=ts,
                         mov_end_time=reward_times_end[idx],
                         fl_suffix='DA_spk-tr{}'.format(idx+1))

    def animate_tr_by_tr_loc(self, frame_dur=100, summary=True):
        """ create animation based on the time stamps (separating the trials)        
            derived from the agent's position data.

        Parameters
        ----------
        frame_dur : float, optional
            duration of individual frames in ms. The default is 100.
        summary : bool, optional
            whether to reduce the computation time by cutting down
            the number of trials. The default is True.

        Returns
        -------
        None.

        """
        init_pos = np.where((self.pos.pos_xy[:, 0] == 0) &\
                            (self.pos.pos_xy[:, 1] == 0))[0]

        init_pos_ex_begin = self.pos.pos_time[init_pos[1:][np.diff(init_pos)>1]]

        end_times = np.hstack((init_pos_ex_begin, self.pos.pos_time[-1]))
        start_times = np.hstack((0.0, init_pos_ex_begin))

        if summary & (start_times.size >= self.max_num_anims_per_session):
            print('Too many successful trials! Animating only for the first'+
                  ' {} trials and the last one ...'.format(self.max_num_anims_per_session))

            start_times = np.hstack((start_times[0:5], start_times[-1]))
            end_times = np.hstack((end_times[0:5], end_times[-1]))               

        for idx, ts in enumerate(start_times):
            print('\nRendering animation for trial #{} distinguished by location data'.format(idx+1))

            self.__animate(frame_dur=frame_dur, mov_st_time=ts,
                         mov_end_time=end_times[idx],
                         fl_suffix='locfl-tr{}'.format(idx+1))
            
    def plot_rat_pos_tr_by_tr_loc(self, fl_suffix='line', frm='pdf'):
        """ plotting the agent's position based on position file.
            It does not fit here and should move to a related class.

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
        init_pos = np.where((self.pos.pos_xy[:, 0] == 0) &\
                            (self.pos.pos_xy[:, 1] == 0))[0]
        init_pos_ex_begin = self.pos.pos_time[init_pos[1:][np.diff(init_pos) > 1]]
        start_times = np.hstack((0.0, init_pos_ex_begin))

        for idx, ts in enumerate(start_times):
            print("\nRat's trajectory for trial #{} determined by location data".format(idx+1))

            fig, ax = plt.subplots()
            ax.set_xlim((self.weight.place_locs[:, 0].min()-.5,
                         self.weight.place_locs[:, 0].max()+.5))

            ax.set_ylim((self.weight.place_locs[:, 1].min()-.5,
                         self.weight.place_locs[:, 1].max()+.5))

            ax.plot(self.pos.pos_xy[:, 0], self.pos.pos_xy[:, 1],
                    color='blue', label='traversed path')
            ax.plot(self.pos.pos_xy[0, 0], self.pos.pos_xy[0, 1], marker='o',
                    color='green', label='initial position')
            ax.plot(self.pos.pos_xy[-1, 0], self.pos.pos_xy[-1, 1], marker='o',
                    color='red', label='final position')

            ax.hlines(self.opn_fld_ylim[0],self.opn_fld_xlim[0],self.opn_fld_xlim[1],
                      color='dimgray', label='environment')
            ax.hlines(self.opn_fld_ylim[1],self.opn_fld_xlim[0],self.opn_fld_xlim[1],
                      color='dimgray')
            ax.vlines(self.opn_fld_xlim[0],self.opn_fld_ylim[0],self.opn_fld_ylim[1],
                      color='dimgray')
            ax.vlines(self.opn_fld_xlim[1],self.opn_fld_ylim[0],self.opn_fld_ylim[1],
                      color='dimgray')
            ax.set_title('trajectory trial:{}'.format(idx+1))

            ax.set_xlabel('x (a.u.)')
            ax.set_ylabel('y (a.u.)')
            ax.legend()
            fig.savefig(os.path.join(self.fig_path,
                                     'ratpos-{:s}-tr{:d}.{}'.format(fl_suffix,
                                                                    idx+1,
                                                                    frm)),
                        format=frm)
            plt.close(fig)
 