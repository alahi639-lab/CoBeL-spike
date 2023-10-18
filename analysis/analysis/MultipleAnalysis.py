#!/usr/bin/env python3

import sys
import os
import json
import numpy as np
import matplotlib.pyplot as plt

from matplotlib.patches import Wedge
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.animation import FuncAnimation, writers

from .SpikefileNest import SpikefileNest
from .Weight import Weight
from .PositionFile import PositionFile
from .RepresentationVisualization import RepresentationVisualization as RV
from .PlotHelper import add_goal_zone, add_obstacles, add_tmaze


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
    flname_dict: Array
        1d or 2d Array specifying the different subplots and their position in the animation.
        The Array should contain 'loc' and 'weight'.
        Other subplots are e.g. 'action', 'action_ring', 'place', 'grid', 'border', 'BLANK'. 
        Example: flname_dict=[['loc', 'action', 'place']
                             ,['weight', 'grid', 'border']]
    fig_path: String
    """
    def __init__(self, 
                 path, 
                 flname_dict=[], 
                 fig_path=None):
        self.path = path
        self.fig_path = fig_path
        self.max_num_anims_per_session = 5

        self._read_sim_data(data_path='../openfield', sim_file='sim_params.json')
        self.flname_dict = np.array(flname_dict)
        self.entries = {}
        for entry in self.flname_dict.flatten():
            if entry in self.entries or entry == 'BLANK':
                continue
            elif entry == 'loc':
#                pop = PositionFileAdapter(path, 'agents_location.dat', fig_path=fig_path)
                pop = PositionFile(path, 'locs_time.dat', fig_path=fig_path)
                pop.read_pos_file()
            elif entry == 'weight' or entry == 'p_stack':
                pop = Weight(path, 'place-0.csv', fig_path=fig_path)
                pop.read_files()
            elif entry == 'fmap':
                gpos_path = '../data/test/' # TODO construct filepath from params
                pop = RV(gpos_path, 'grid_pos.json', fig_path=fig_path, cal_covarage=True,
                          firing_rate_quota=.75, param_file={'sim': 'sim_params.json', 
                                    'net': 'network_params_spikingnet.json',
                                    'env': 'env_params.json'}, resolution=50)
            else:
                try:
                    if entry == 'action_ring':
                        pop = SpikefileNest(path, f'action-0.gdf', fig_path=fig_path)
                    else:
                        pop = SpikefileNest(path, f'{entry}-0.gdf', fig_path=fig_path)

                    if entry == 'action' or entry == 'action_ring':
                        pop.check_pop_size(f'actionID_dir.dat')
                    else:
                        pop.check_pop_size(f'{entry}ID_pos.dat')
                    pop.calc_avg_fr()
                except FileNotFoundError:
                    print(f'{entry} cell population not found for this simulation!')
                    i = np.nonzero(self.flname_dict == entry)
                    self.flname_dict[i][0] = 'BLANK'
                    continue
            self.entries[entry] = [pop]     


        
        

    def _read_sim_data(self, data_path='../openfield', sim_file='sim_params.json', env_file='env_params.json'):
        self.sim_file_path = os.path.join(data_path, sim_file)
        with open(self.sim_file_path, "r") as f:
            self.sim_dict = json.load(f)
        self.env_file_path = os.path.join(data_path, env_file)
        with open(self.env_file_path, "r") as f:
            self.env_dict = json.load(f)
        # with open(sim_file, 'r') as fl:
        #     net_dict = json.load(fl)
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
            self.horiz_lab = np.array([0, self.xmax_position - self.xmin_position])
            self.vert_lab = np.array([0, self.ymax_position - self.ymin_position])
#            self.reward_recep_field = self.sim_dict['goal']['reward_recep_field']
#            self.goal_x = self.sim_dict['goal']['x_position']
#            self.goal_y = self.sim_dict['goal']['y_position']
        else:
            print("environment {} undefined".format(self.sim_env))
            raise NotImplementedError
#        self.reward_recep_field = self.sim_dict['goal']['reward_recep_field']
#        self.goal_x = self.sim_dict['goal']['x_position']
#        self.goal_y = self.sim_dict['goal']['y_position']


    def _border(self, y_min, y_max, x_min, x_max, key):
        cl = 'dimgray' #cl = "k"
        lw_ = 2
        ls = ':' #ls = 'solid'

        self.ax[key].vlines(y_min, x_min, x_max, color=cl, lw=lw_, linestyle=ls)
        self.ax[key].vlines(y_max, x_min, x_max, color=cl, lw=lw_, linestyle=ls)
        self.ax[key].hlines(x_min, y_min, y_max, color=cl, lw=lw_, linestyle=ls)
        self.ax[key].hlines(x_max, y_min, y_max, color=cl, lw=lw_, linestyle=ls)  


    def __anim_init(self, trial_start_time):
        """ 
        Initialization function for the 'animation' module of 'matplotlib'
        """
        st_time = self.time_bins[0]
        for key, item in self.entries.items():
            if key == "loc":
                self.ax[key].set_title('trajectory')
                self.ax[key].set_aspect((self.opn_fld_ylim[1]-self.opn_fld_ylim[0])/(self.opn_fld_xlim[1]-self.opn_fld_xlim[0]))
                self.ax[key].set_box_aspect(1)
                self.ax[key].set_xlim(self.xmin_position, self.xmax_position)
                self.ax[key].set_ylim(self.ymin_position, self.ymax_position)
                self.ax[key].set_xticks(ticks=self.opn_fld_xlim, labels=self.horiz_lab)
                self.ax[key].set_yticks(ticks=self.opn_fld_ylim, labels=self.vert_lab)
                if self.sim_env == 'tmaze':
                    add_tmaze(self.ax[key], self.env_dict)
            elif key == "weight":
                self.ax[key].set_title('vector field')
                self.ax[key].set_aspect((self.opn_fld_ylim[1]-self.opn_fld_ylim[0])/(self.opn_fld_xlim[1]-self.opn_fld_xlim[0]))
                self.ax[key].set_box_aspect(1)
                self.ax[key].set_xlim((item[0].place_locs[:, 0].min() - .5, item[0].place_locs[:, 0].max() + .5))
                self.ax[key].set_ylim((item[0].place_locs[:, 0].min() - .5, item[0].place_locs[:, 0].max() + .5))
                weight_field = self.entries["weight"][0].vector_field(time=trial_start_time)
                self.vec_field = self.ax["weight"].quiver(
                    self.entries["weight"][0].place_locs[:, 0], 
                    self.entries["weight"][0].place_locs[:, 1],
                    weight_field[0, :], weight_field[1, :], 
                    scale_units='xy', angles='xy', scale=.2
                    )
                self.ax[key].set_xticks(ticks=self.opn_fld_xlim, labels=self.horiz_lab)
                self.ax[key].set_yticks(ticks=self.opn_fld_ylim, labels=self.vert_lab)
                if self.sim_env == 'tmaze':
                    add_tmaze(self.ax[key], self.env_dict)
            elif key == "p_stack":
                self.ax[key].set_title('place vector stack')
                self.ax[key].set_aspect((self.opn_fld_ylim[1]-self.opn_fld_ylim[0])/(self.opn_fld_xlim[1]-self.opn_fld_xlim[0]))
                self.ax[key].set_box_aspect(1)
                self.ax[key].set_xlim((item[0].place_locs[:, 0].min() - .5, item[0].place_locs[:, 0].max() + .5))
                self.ax[key].set_ylim((item[0].place_locs[:, 0].min() - .5, item[0].place_locs[:, 0].max() + .5))
                field_pos, arrows, n = item[0].calc_vector_field_stack_at_time(trial_start_time, cell_type='place')
                self.p_stack = self.ax['p_stack'].quiver(
                        field_pos[0, :], field_pos[1, :],
                      arrows[0, :] / n, arrows[1, :] / n,
                      scale_units='xy', angles='xy', scale=1)
                self.ax[key].set_xticks(ticks=self.opn_fld_xlim, labels=self.horiz_lab)
                self.ax[key].set_yticks(ticks=self.opn_fld_ylim, labels=self.vert_lab)
                if self.sim_env == 'tmaze':
                    add_tmaze(self.ax[key], self.env_dict)
            elif key == 'fmap':
                self.ax[key].set_title('firing map')
                self.ax[key].set_aspect((self.opn_fld_ylim[1]-self.opn_fld_ylim[0])/(self.opn_fld_xlim[1]-self.opn_fld_xlim[0]))
                self.ax[key].set_box_aspect(1)
                self.ax[key].set_xlim(self.xmin_position, self.xmax_position)
                self.ax[key].set_ylim(self.ymin_position, self.ymax_position)
                x, y, field = self.entries['fmap'][0].plot_firing_maps_on_ax(self.ax['fmap'])
                pcolor = self.ax['fmap'].pcolormesh(x, y, field)
                self.entries['fmap'].append(pcolor)
                plt.colorbar(pcolor, ax=self.ax['fmap'], orientation="vertical")
                self.ax[key].set_xticks(ticks=self.opn_fld_xlim, labels=self.horiz_lab)
                self.ax[key].set_yticks(ticks=self.opn_fld_ylim, labels=self.vert_lab)
                if self.sim_env == 'tmaze':
                    add_tmaze(self.ax[key], self.env_dict)
            elif key == 'action_ring':
                self.ax[key].set_title('action cells')
                fr_range = (item[0].fr_vec_smth.min(), item[0].fr_vec_smth.max())

                # Define the center of the donut
                center = (0, 0)

                # Define the inner and outer radii of the donut
                inner_radius = 0.8
                outer_radius = 1.0
                label_placement = 1.1

                # Define the number of data points (entries)
                num_entries = 40

                # Calculate the angles for the wedges
                angles = (np.linspace(360, 0, num_entries, endpoint=False) + 85) % 360 

                # Create a colormap for the heatmap
                cmap = plt.get_cmap('viridis')

                # Normalize the data values to the range [0, 1]
                norm = Normalize(vmin=fr_range[0], vmax=fr_range[1])

                # Calculate the width of each wedge
                wedge_width = outer_radius - inner_radius
                # Create a list to hold the Wedge patches for each entry
                wedges = []
                color = cmap(norm(0))  # Initialize with a dummy value (0)
                for i in range(num_entries):
                    inner_wedge = Wedge(center, outer_radius, angles[i], angles[i] + 360 / num_entries, width=wedge_width, facecolor=color)
                    self.ax[key].add_patch(inner_wedge)
                    wedges.append(inner_wedge)
                    if i % 5 == 0:
                        label_x = label_placement * np.cos(np.deg2rad(angles[i] + 360 / num_entries / 2))
                        label_y = label_placement * np.sin(np.deg2rad(angles[i] + 360 / num_entries / 2))
                        self.ax[key].text(label_x, label_y, str(i), ha='center', va='center', fontsize=8, color='black')  # Changed text color to black

                # Set aspect ratio to be equal so the plot is circular
                self.ax[key].set_aspect('equal')

                # Set axis limits
                self.ax[key].set_xlim(-1.2, 1.2)
                self.ax[key].set_ylim(-1.2, 1.2)

                # Remove axis labels and ticks
                self.ax[key].axis('off')

                # Create a colorbar for the heatmap
                sm = ScalarMappable(cmap=cmap, norm=norm)
                sm.set_array([])  # Required for the colorbar
                cbar = plt.colorbar(sm, ax=self.ax[key])
                cbar.set_label('Values')

                self.entries[key].append(wedges)
                self.entries[key].append(cmap)
                self.entries[key].append(norm)
            else:
                self.ax[key].set_title(f'{key} cells')
                fr_range = (item[0].fr_vec_smth.min(), item[0].fr_vec_smth.max())
                fr_mat = item[0].fr_vec_smth[:,(item[0].hist_edges >= st_time) & (item[0].hist_edges < st_time + self.frame_dur_fr)]
                time_vec = item[0].hist_edges[(item[0].hist_edges >= st_time) & (item[0].hist_edges < st_time + self.frame_dur_fr)]
                time_vec -= st_time
                neuron_ids = np.arange(item[0].neuron_ids.min(), item[0].neuron_ids.max() + 1)
                if fr_mat.size == 0:
                    pcolor = self.ax[key].pcolormesh(np.arange(0, self.frame_dur_fr) ,neuron_ids, np.zeros((fr_mat.shape[0], self.frame_dur_fr)), edgecolors=None, vmin=fr_range[0], vmax=fr_range[1], shading='auto')
                    self.entries[key].append(pcolor)
                    self.entries[key].append(self.frame_dur_fr)
                else:
                    pcolor = self.ax[key].pcolormesh(time_vec, neuron_ids, fr_mat, edgecolors=None, vmin=fr_range[0], vmax=fr_range[1], shading='auto')
                    self.entries[key].append(pcolor)
                    self.entries[key].append(len(time_vec))
                plt.colorbar(pcolor, ax=self.ax[key], orientation="vertical")

        self.dot_pos, = self.ax["loc"].plot(self.entries["loc"][0].pos_xy[0, 0], self.entries["loc"][0].pos_xy[0, 1], color='blue', marker='o')
        self.line_pos, = self.ax["loc"].plot(self.entries["loc"][0].pos_xy[0, 0], self.entries["loc"][0].pos_xy[0, 1], color='blue', linestyle='-')
        
#        if 'weight' in self.entries:
#        if 'fmap' in self.entries:
        
        
        border_flag = True
        if border_flag:
            if 'weight' in self.entries:
                self._border(self.entries["weight"][0].place_locs[:, 0].min(), self.entries["weight"][0].place_locs[:, 0].max(), self.entries["weight"][0].place_locs[:, 1].min(), self.entries["weight"][0].place_locs[:, 1].max(), "weight")
            if 'loc' in self.entries:
                self._border(self.opn_fld_ylim[0], self.opn_fld_ylim[1], self.opn_fld_xlim[0], self.opn_fld_xlim[1], "loc")

        if not self.hide_goal:
            add_goal_zone(self.ax["loc"], self.sim_dict)
            

        if self.env_dict['environment']['obstacles']['flag']:
            add_obstacles(self.ax["loc"], self.env_dict)
            
        
            

    def __update(self, cnt):
        """ 
        update function for the 'animation' module of 'matplotlib'
        
        Parameter
        ----------
        cnt : int
            The iterator (implicitly) provided by the 'animation' method
            of the 'matplotlib'.
            
        Returns
        -------
        Outputs of the plot, pcolor and etc.
        """
        arr = []
        
        sys.stdout.write('\r{:.1f}%'.format(cnt / self.nframes * 100))
        sys.stdout.flush()
        T = self.time_bins[cnt]
        self.fig.suptitle('Time = {} s'.format(np.around(T/1000, 1)))

        for key, item in self.entries.items():
            if key == "loc": 
                if cnt != 0:
                    self.line_pos.set_data(
                        item[0].pos_xy[(item[0].pos_time <= T) & (item[0].pos_time >= self.time_bins[0]), 0],
                        item[0].pos_xy[(item[0].pos_time <= T) & (item[0].pos_time >= self.time_bins[0]), 1]
                    )
                    self.dot_pos.set_data(
                        item[0].pos_xy[abs(item[0].pos_time - T) < 1e-2, 0],
                        item[0].pos_xy[abs(item[0].pos_time - T) < 1e-2, 1]
                    )
                    arr.append(self.line_pos)
                    arr.append(self.dot_pos)
            elif key == "weight":
                continue #trying this out- vector fields should generally only update at the moment between animations
#                if (cnt == 0) | (cnt == self.nframes - 1):
#                    weight_field = item[0].vector_field(time=T)
#                    self.vec_field.set_UVC(weight_field[0, :], weight_field[1, :])
#                    self.ax[key].set_title('Vector field, update at {} s'.format(np.around(T/1000, 1)))
#                    arr.append(self.vec_field)
            elif key == 'fmap':
                continue # firing maps don't change during trials
            elif key == 'p_stack':
                continue # vector fields should generally only update at the moment between animations
            elif key == 'action_ring':
                if cnt != 0:
                    previousT = self.time_bins[cnt-1]
                else:
                    previousT = 0

                fr_mat = item[0].fr_vec_smth[:,(item[0].hist_edges >= previousT) & (item[0].hist_edges < T)]
                if fr_mat.shape[1] >= 1:
                    fr_mat = np.mean(fr_mat, 1)[:, np.newaxis]
                else:
                    zeros = np.zeros((fr_mat.shape[0], 1-fr_mat.shape[1]))
                    fr_mat = np.concatenate((zeros, fr_mat), axis=1)

                # Update the colors of the wedges for the current frame
                for i, wedge in enumerate(item[1]):
                    # color = item[2](item[3](fr_mat[39-i]))
                    color = item[2](item[3](fr_mat[i]))
                    wedge.set_facecolor(color)
                    arr.append(wedge)     
            else:
                fr_mat = item[0].fr_vec_smth[:,(item[0].hist_edges >= T - item[2]) & (item[0].hist_edges < T)]
                if fr_mat.shape[1] != item[2]:
                    zeros = np.zeros((fr_mat.shape[0], item[2]-fr_mat.shape[1]))
                    if self.time_bins[cnt] < 500:
                        fr_mat = np.concatenate((zeros, fr_mat), axis=1)
                    else:
                        fr_mat = np.concatenate((fr_mat, zeros), axis=1)
                item[1].set_array(fr_mat.ravel())
                arr.append(item[1])
        return arr


    def __animate(self, frame_dur=50, mov_st_time=0, mov_end_time=10e3, frame_dur_fr=500, bin_size=1, dpi=100, fl_suffix=''):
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
            It can, e.g., be us        except ValueError:
            print("No dopamine file")ed to distinguish outcome of different simulations.
            The default is ''.

        Returns
        -------
        None.

        """
        SMALL_SIZE = 12
        MEDIUM_SIZE = 14
        BIGGER_SIZE = 16

        plt.rc('font', size=SMALL_SIZE)          # controls default text sizes
        plt.rc('axes', titlesize=MEDIUM_SIZE)     # fontsize of the axes title
        plt.rc('axes', labelsize=SMALL_SIZE)    # fontsize of the x and y labels
        plt.rc('xtick', labelsize=SMALL_SIZE)    # fontsize of the tick labels
        plt.rc('ytick', labelsize=SMALL_SIZE)    # fontsize of the tick labels
        plt.rc('legend', fontsize=SMALL_SIZE)    # legend fontsize
        plt.rc('figure', titlesize=BIGGER_SIZE)  # fontsize of the figure title    

        self.frame_dur = frame_dur
        self.frame_dur_fr = frame_dur_fr
        self.time_bins = np.hstack((np.arange(mov_st_time, mov_end_time, frame_dur), mov_end_time))
        self.nframes = self.time_bins.size
        self.fig, self.ax = plt.subplot_mosaic(
            self.flname_dict,
            empty_sentinel="BLANK",
            figsize=(16, 9), 
            layout="tight"
        )     
        
        self.__anim_init(mov_st_time)
        anim = FuncAnimation(
            self.fig, 
            self.__update, 
            frames=self.nframes, 
            interval=50, 
            blit=False,
            repeat=False
        )
        
        writer=writers['ffmpeg'](fps=15, metadata=dict(artist='Nejad'), bitrate=1800)
        path = os.path.join(self.fig_path, 'pos-vecfield-frs-{}.mp4'.format(fl_suffix))
        anim.save(path, writer=writer, dpi=dpi)
        plt.close(self.fig)
        
        for key, item in self.entries.items():
            if key in ['loc', 'weight', 'fmap', 'p_stack']:
                continue
            if key == 'action_ring':
                item.pop()
            item.pop()
            item.pop()


    def animate_tr_by_tr_DA(self, dopamine, frame_dur=100, dpi=100):
        """ 
        create animation based on the time stamps (separating the trials)        
            derived from the spiking data of the dopamine neurons.
        Parameters
        ----------
        frame_dur : float, optional
            duration of individual frames in ms. The default is 100.

        Returns
        -------
        None.

        """
        dopamine = SpikefileNest(self.path, f'{dopamine}.gdf', fig_path=self.fig_path)
        dop_spks = dopamine.spk_data.get_group(0).time.values
        ids = np.hstack((np.where(np.abs(np.diff(dop_spks) - 0.1) > 1e-2)[0], -1))
        reward_times_end = np.hstack((dop_spks[ids], self.entries["loc"][0].pos_time[-1]))
        reward_times_st = np.hstack((0, dop_spks[ids]))
        for idx, (ts, es) in enumerate(zip(reward_times_st, reward_times_end)):
            print('\nRendering animation for trial #{} distinguished by DA spike times'.format(idx + 1))
            self.__animate(frame_dur=frame_dur, mov_st_time=ts, mov_end_time=es, dpi=dpi, fl_suffix='DA_spk-tr{}'.format(idx + 1))


    def animate_tr_by_tr_loc(self, frame_dur=100, dpi=100, summary=True):
        """ 
        create animation based on the time stamps (separating the trials)        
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

#        """   
#        init_pos = np.where((self.entries["loc"][0].pos_xy[:, 0] == self.sim_dict['start']['x_position']) &
#                            (self.entries["loc"][0].pos_xy[:, 1] == self.sim_dict['start']['y_position']))[0]
#        init_pos_ex_begin = self.entries["loc"][0].pos_time[init_pos[1:][np.diff(init_pos) > 1]]

#        start_times = np.hstack((0.0, init_pos_ex_begin))
#        end_times = np.hstack((init_pos_ex_begin, self.entries["loc"][0].pos_time[-1]))
        
        trial_times = self.entries["loc"][0].get_times_from_pos_file()
        start_times = [trial['start_time'] for trial in trial_times]
        end_times = [trial['end_time'] for trial in trial_times]
        max_trs = self.sim_dict['max_num_trs']
        if len(start_times) > max_trs:
            start_times = start_times[0:max_trs]
            end_times = end_times[0:max_trs]

        if summary and (len(start_times) >= self.max_num_anims_per_session):
            print('Too many successful trials! Animating only for the first' + ' {} trials and the last one ...'.format(self.max_num_anims_per_session))
            start_times = np.hstack((start_times[0:5], start_times[-1]))
            end_times = np.hstack((end_times[0:5], end_times[-1]))
        for idx, (ts, es) in enumerate(zip(start_times, end_times)):
            print('\nRendering animation for trial #{} distinguished by location data'.format(idx + 1))
            self.__animate(frame_dur=frame_dur, mov_st_time=ts, mov_end_time=es, dpi=dpi, fl_suffix='locfl-tr{}'.format(idx + 1))


'''
    def plot_rat_pos_tr_by_tr_loc(self, fl_suffix='line', frm='pdf'):
        """ 
        plotting the agent's position based on position file.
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
        init_pos = np.where((self.entries["loc"][0].pos_xy[:, 0] == self.sim_dict['start']['x_position']) & 
                            (self.entries["loc"][0].pos_xy[:, 1] == self.sim_dict['start']['y_position']))[0]
        init_pos_ex_begin = self.entries["loc"][0].pos_time[init_pos[1:][np.diff(init_pos) > 1]]

        start_times = np.hstack((0.0, init_pos_ex_begin))

        for idx, ts in enumerate(start_times):
            print("\nRat's trajectory for trial #{} determined by location data".format(idx + 1))

            fig, ax = plt.subplots()
            ax.set_xlim((self.entries["weight"][0].place_locs[:, 0].min() - .5, self.entries["weight"][0].place_locs[:, 0].max() + .5))

            ax.set_ylim((self.entries["weight"][0].place_locs[:, 1].min() - .5, self.entries["weight"][0].place_locs[:, 1].max() + .5))

            ax.plot(self.entries["loc"][0].pos_xy[:, 0], self.entries["loc"][0].pos_xy[:, 1], color='blue', label='traversed path')
            ax.plot(self.entries["loc"][0].pos_xy[0, 0], self.entries["loc"][0].pos_xy[0, 1], marker='o', color='green', label='initial position')
            ax.plot(self.entries["loc"][0].pos_xy[-1, 0], self.entries["loc"][0].pos_xy[-1, 1], marker='o', color='red', label='final position')

            ax.hlines(self.opn_fld_ylim[0], self.opn_fld_xlim[0], self.opn_fld_xlim[1], color='dimgray',
                      label='environment')
            ax.hlines(self.opn_fld_ylim[1], self.opn_fld_xlim[0], self.opn_fld_xlim[1], color='dimgray')
            ax.vlines(self.opn_fld_xlim[0], self.opn_fld_ylim[0], self.opn_fld_ylim[1], color='dimgray')
            ax.vlines(self.opn_fld_xlim[1], self.opn_fld_ylim[0], self.opn_fld_ylim[1], color='dimgray')
            ax.set_title('trajectory trial:{}'.format(idx + 1))

            ax.set_xlabel('x (a.u.)')
            ax.set_ylabel('y (a.u.)')
            ax.legend()
            fig.savefig(os.path.join(self.fig_path, 'ratpos-{:s}-tr{:d}.{}'.format(fl_suffix, idx + 1, frm)),
                        format=frm)
            plt.close(fig)
'''
