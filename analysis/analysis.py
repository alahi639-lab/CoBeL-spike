#!/usr/bin/env python3

import matplotlib.pyplot as plt
from matplotlib import cm
import numpy as np
from scipy import stats
import pandas as pd
import os
import matplotlib.animation as animation
import json
import copy
import sys

class posfile_json():
    
    def __init__(self, data_path, filename, fig_path):
        
        print("Starting processing agent's location using json file ...\n")
        
        self.file_path = os.path.join(data_path, filename)
        if not os.path.exists(self.file_path):
            print('Could not find {}. Check whether the data file exists' + \
                  ' and whether the path to the file is correct!'.format(filename))
        if not os.path.exists(fig_path):
            os.makedirs(fig_path)
        self.fig_path = fig_path
        # self.bin_width = 50.0
        # self.ms_scale = 1000.0
        with open('../openfield/network_params_spikingnet.json', 'r') as fl:
            tmp_dict = json.load(fl)
        self.env_extent = tmp_dict['place']['spatial_prop']
        self.fl_type = filename.split('.')[-1]
        
    def read_pos_file(self):
        
        print('\tposfile_json: Reading json position file: {} ...\n'.format(self.file_path))
        
        if self.fl_type=='json':
            tmp = pd.read_json(self.file_path)
            self.pos_data = tmp.loc['obervation']
        else:
            self.pos_data = []
            tmp = pd.read_csv(self.file_path, sep='\t')
            groups = tmp.trial.unique()
            g_tmp = tmp.groupby(by='trial')
            for g_id in groups:
                self.pos_data.append(g_tmp.get_group(g_id).values[:,1:])
            
    def get_xy_lims(self):
        
        self.horiz_lim = np.array([0, 1])*self.env_extent['width'] -\
               self.env_extent['width']/2
               
        self.vert_lim = np.array([0, 1])*self.env_extent['height'] -\
               self.env_extent['height']/2
        
    def plot_rat_pos(self, fl_suffix='line', frm='pdf'):
        
        print("\tposfile_json: Plotting (line) agent's position ...\n")
        
        if not hasattr(self, 'pos_data'):
            self.read_pos_file()
            
        if not hasattr(self, 'vert_lim'):
            self.get_xy_lims()
        
        for ind, p_data in enumerate(self.pos_data):
        
            rat_pos = np.array(p_data)
            fig, ax = plt.subplots()
            ax.plot(rat_pos[:, 0], rat_pos[:, 1],
                    color='blue', label='traversed path')
            ax.plot(rat_pos[0, 0], rat_pos[0, 1], marker='o',
                    color='green', label='initial position')
            ax.plot(rat_pos[-1, 0], rat_pos[-1, 1], marker='o',
                    color='red', label='final position')
            # ax.set_xlim((self.net_obj.xmin, self.net_obj.xmax))
            # ax.set_ylim((self.net_obj.ymin, self.net_obj.ymax))
            ax.set_xlabel('x (a.u.)')
            ax.set_ylabel('y (a.u.)')
            ax.set_xlim(self.horiz_lim)
            ax.set_ylim(self.vert_lim)
            ax.legend()
            fig.savefig(os.path.join(self.fig_path,
                                     'ratpos-{:s}-tr{:d}.{}'.format(fl_suffix,
                                                                    ind+1,
                                                                    frm)),
                        format=frm)
            plt.close(fig)
            
    def plot_rat_pos_arrow(self, fl_suffix='arrow', frm='pdf'):
        
        print("\tposfile_json: Plotting (arrow) agent's position ...\n")
        
        if not hasattr(self, 'pos_data'):
            self.read_pos_file()
            
        if not hasattr(self, 'vert_lim'):
            self.get_xy_lims()
        
        for ind, p_data in enumerate(self.pos_data):
        
            rat_pos = np.array(p_data)
            fig, ax = plt.subplots()
            # ax.plot(rat_pos[:, 0], rat_pos[:, 1],
            #         color='blue', label='traversed path')
            ax.quiver(rat_pos[:-1, 0], rat_pos[:-1, 1], 
                      rat_pos[1:, 0] - rat_pos[:-1, 0],
                      rat_pos[1:, 1] - rat_pos[:-1, 1],
                      scale_units='xy', angles='xy', scale=1)
            ax.plot(rat_pos[0, 0], rat_pos[0, 1], marker='o',
                    color='green', label='initial position')
            ax.plot(rat_pos[-1, 0], rat_pos[-1, 1], marker='o',
                    color='red', label='final position')
            # ax.set_xlim((self.net_obj.xmin, self.net_obj.xmax))
            # ax.set_ylim((self.net_obj.ymin, self.net_obj.ymax))
            ax.set_xlabel('x (a.u.)')
            ax.set_ylabel('y (a.u.)')
            ax.set_xlim(self.horiz_lim)
            ax.set_ylim(self.vert_lim)
            ax.legend()
            fig.savefig(os.path.join(self.fig_path,
                                     'ratpos-{:s}-tr{:d}.{}'.format(fl_suffix,
                                                                    ind+1,
                                                                    frm)),
                        format=frm)
            plt.close(fig)
            
    def plot_pos_action(self, fl_suffix='pos-action', frm='pdf',
                        path_dic={'data_path': None,
                                  'filename': None}):
        
        print("\tposfile_json: Plotting agent's position and action vs. time ...\n")
        
        if not hasattr(self, 'pos_data'):
            self.read_pos_file()
            
        if not hasattr(self, 'vert_lim'):
            self.get_xy_lims()
            
        st_time = 0.0
        sim_res = 0.1
        
        spk_obj = spikefile_nest(path_dic['data_path'],
                                 path_dic['filename'],
                                 self.file_path)
        spk_obj.calc_avg_fr()
        
        for ind, p_data in enumerate(self.pos_data):
            
            rat_pos = np.array(p_data)
            time_vec = np.arange(st_time, st_time + rat_pos.shape[0], 1)*sim_res
            
            fr = spk_obj.fr_vec[:, (spk_obj.hist_edges>=time_vec[0]) & \
                                    (spk_obj.hist_edges<time_vec[-1])]
            time_hist = spk_obj.hist_edges[(spk_obj.hist_edges>=time_vec[0]) & \
                                          (spk_obj.hist_edges<time_vec[-1])]
            
            fig, ax = plt.subplots(nrows=2, ncols=1, sharex=True)
            
            neuron_ids = np.arange(spk_obj.neuron_ids.min(),
                                   spk_obj.neuron_ids.max()+1)
            im = ax[0].pcolor(time_hist, neuron_ids, fr,
                              edgecolors='none')
            ax[0].set_ylabel('Neuron IDs')
            
            ax[1].plot(time_vec, rat_pos[:, 0], color='red', label='x')
            ax[1].plot(time_vec, rat_pos[:, 1], color='blue', label='y')
            ax[1].set_xlabel('Time (ms)')
            ax[1].set_ylabel('Coordinate (a.u.)')
            # ax[1].set_xlim(self.horiz_lim)
            ax[1].set_ylim(self.vert_lim)
            ax[1].legend()
            
            fig.subplots_adjust(right=0.8)
            cbar_ax = fig.add_axes([0.85, 0.15, 0.05, 0.7])
            plt.colorbar(im, cax=cbar_ax)
            
            fig.savefig(os.path.join(self.fig_path,
                                     'ratpos+fr-{:s}-tr{:d}.{}'.format(fl_suffix,
                                                                       ind+1,
                                                                       frm)),
                        format=frm)
            plt.close(fig)
            
            st_time = st_time + rat_pos.shape[0]
            
    def plot_dir_dist(self, fl_suffix='phase_dist', frm='pdf'):
        
        print("\tposfile_json: Plotting the distribution of agent's movement direction ...\n")
        
        for ind, p_data in enumerate(self.pos_data):
            
            rat_pos = np.array(p_data)
            
            x_vecs = np.diff(rat_pos[:, 0])
            y_vecs = np.diff(rat_pos[:, 1])
            
            phases = np.arctan2(x_vecs, y_vecs)/np.pi*180
            hist_edges = np.arange(-180, 180, 1)
            hist_edges_phase = (hist_edges[:-1] + hist_edges[1:])/2
            hist_vals_phase = np.histogram(phases, hist_edges,
                                           density=True)[0]
            
            fig, ax = plt.subplots()
            
            ax.bar(hist_edges_phase, hist_vals_phase)
            ax.set_xlabel('Movement direction (degree)')
            ax.set_ylabel('Probability')
            fig.savefig(os.path.join(self.fig_path,
                                     'ratmovvec-{:s}-tr{:d}.{}'.format(fl_suffix,
                                                                       ind+1,
                                                                       frm)),
                        format=frm)
            plt.close(fig)
            
    def plot_dir_dist_nonzero(self, fl_suffix='phase_dist', frm='pdf'):
        
        for ind, p_data in enumerate(self.pos_data):
            
            rat_pos = np.array(p_data)
            
            x_vecs = np.diff(rat_pos[:, 0])
            y_vecs = np.diff(rat_pos[:, 1])
            
            phases = np.arctan2(x_vecs[(x_vecs!=0) & (y_vecs!=0)],
                                y_vecs[(x_vecs!=0) & (y_vecs!=0)])/np.pi*180
            hist_edges = np.arange(-180, 180, 1)
            hist_edges_phase = (hist_edges[:-1] + hist_edges[1:])/2
            hist_vals_phase = np.histogram(phases, hist_edges,
                                           density=True)[0]
            
            fig, ax = plt.subplots()
            
            ax.bar(hist_edges_phase, hist_vals_phase)
            ax.set_xlabel('Movement direction (degree)')
            ax.set_ylabel('Probability')
            fig.savefig(os.path.join(self.fig_path,
                                     'ratmovvec-{:s}-tr{:d}.{}'.format(fl_suffix,
                                                                       ind+1,
                                                                       frm)),
                        format=frm)
            plt.close(fig)
            
    # def save_movie_hr_highs_hdf(self, fps=15, time_step=0.01, tr_key='rep_0',
    #                             fl_name='./movie_hr_hold_prev_state',
    #                             inc_raster=False, min_time=None, max_time=None):
        
    #     # self.fig = plt.figure()
    #     # self.ax = self.fig.add_subplot()
        
    #     for ind, p_data in enumerate(self.pos_data):
    #         self.fig = plt.figure()
    #         self.ax = self.fig.add_subplot()
        
    #         self.mov_fl_path = fl_name + '-part{}.mp4'.format(ind)
    #         self.p_data_tmp = p_data
    #         nframes = len(p_data)

    #         if inc_raster:
    #             self.plot_spk_loc_hr_frs_raster()
    #         else:
    #             anim = manimation.FuncAnimation(self.fig, self.plot_spk_location_highres_hs, 
    #                                             init_func=self.hs_init, frames=nframes,
    #                                             interval=1, blit=True)
    #         anim.save(self.mov_fl_path, fps=fps, extra_args=['-vcodec', 'libx264'])
    #         plt.close(self.fig)
        
    # def plot_spk_location_highres_hs(self, cnt):
        
    #     self.line.set_data(self.p_data_tmp[cnt, 0],
    #                        self.p_data_tmp[cnt, 1],
    #                        color='red', marker='o')
    
    
    # def hs_init(self):
    #     self.line, = self.ax.plot(self.p_data_tmp[0, 0],
    #                               self.p_data_tmp[0, 1],
    #                               color='blue', marker='o')
    #     return self.line,
    
class posfile_adapter():
    
    def __init__(self, data_path, filename, fig_path=None):
        
        print("Starting processing agent's location using the file from adapters ...\n")
        
        self.file_path = os.path.join(data_path, filename)
        if not os.path.exists(self.file_path):
            print('Could not find {}. Check whether the data file exists' + \
                  ' and whether the path to the file is correct!'.format(filename))
        
        if fig_path is not None:
            if not os.path.exists(fig_path):
                os.makedirs(fig_path)
                
        self.fig_path = fig_path
        # self.bin_width = 50.0
        # self.ms_scale = 1000.0
        with open('../openfield/network_params_spikingnet.json', 'r') as fl:
            tmp_dict = json.load(fl)
        self.env_extent = tmp_dict['place']['spatial_prop']
        self.fl_type = filename.split('.')[-1]
        
    def read_pos_file(self):
        
        print('\tposfile_adapter: Reading file: {} ...\n'.format(self.file_path))
        
        tmp = pd.read_csv(self.file_path, sep='\t')
        self.pos_time = tmp.time.values*1000
        self.pos_xy = tmp.values[:, 1:]
        
    def extract_trs_locfl(self):
        
        print('\tposfile_adapter: Extracting trials from the position file: {} ...\n'.format(self.file_path))
        
        init_pos = np.where((self.pos_xy[:, 0] == 0) &\
                            (self.pos_xy[:, 1] == 0))[0]
            
        init_pos_ex_begin = self.pos_time[init_pos[1:][np.diff(init_pos)>1]]
        
        end_times = np.hstack((init_pos_ex_begin, self.pos_time[-1]))
        start_times = np.hstack((0.0, init_pos_ex_begin))
        
        return start_times, end_times
    
    def plot_rat_pos(self, fl_suffix='line', frm='pdf',
                           vert_lim=(-1.2, 1.2), horiz_lim=(-1.2, 1.2)):
        
        print("\tposfile_adapter: Plotting (line) agent's position ...\n")
        
        self.horiz_lim = horiz_lim
        self.vert_lim  = vert_lim
        
        if not hasattr(self, 'pos_data'):
            self.read_pos_file()
            
        st, end = self.extract_trs_locfl()
        
        for ind in range(st.size):
            
            sel_time = (self.pos_time >= st[ind]) & (self.pos_time < end[ind])
            rat_pos = self.pos_xy[sel_time]
        
            fig, ax = plt.subplots()
            ax.plot(rat_pos[:, 0], rat_pos[:, 1],
                    color='blue', label='traversed path')
            ax.plot(rat_pos[0, 0], rat_pos[0, 1], marker='o',
                    color='green', label='initial position')
            ax.plot(rat_pos[-1, 0], rat_pos[-1, 1], marker='o',
                    color='red', label='final position')
            
            ax.set_xlabel('x (a.u.)')
            ax.set_ylabel('y (a.u.)')
            ax.set_xlim(self.horiz_lim)
            ax.set_ylim(self.vert_lim)
            ax.legend()
            fig.savefig(os.path.join(self.fig_path,
                                     'ratpos-{:s}-tr{:d}.{}'.format(fl_suffix,
                                                                    ind+1,
                                                                    frm)),
                        format=frm)
            plt.close(fig)

class spikefile_nest():
    
    def __init__(self, data_path, filename, fig_path=None):
        
        print("Starting processing spiking data from {} ...\n".format(filename))
        
        self.file_path = os.path.join(data_path, filename)
        if not os.path.exists(self.file_path):
            print('Could not find {}. Check whether the data file exists' + \
                  ' and whether the path to the file is correct!'.format(filename))
        
        if fig_path is not None:
            if not os.path.exists(fig_path):
                os.makedirs(fig_path)
        
        self.fig_path = fig_path
        self.bin_width = 50.0
        self.ms_scale = 1000.0
        
    def read_spike_files(self):
        
        print('\tspikefile_nest: Reading file: {}'.format(self.file_path))
        
        spk_data = pd.read_csv(self.file_path, sep='\t',
                               names=['id', 'time'],
                               index_col=False)
        spk_data.id = spk_data.id - spk_data.id.min()
        grp = spk_data.groupby(by='id')
        
        self.neuron_ids = np.sort(spk_data.id.unique())
        self.spk_data = grp
        self.max_time = spk_data.time.values.max()
        
    def calc_avg_fr(self, bin_size=1):
        
        print('\tspikefile_nest: Calculating average firing rate, bin={}ms ...\n'.format(bin_size))
        
        if not hasattr(self, 'spk_data'):
            self.read_spike_files()
        
        self.time_vec = np.arange(start=0., stop=self.max_time, step=bin_size)
        self.hist_edges = (self.time_vec[:-1] + self.time_vec[1:])/2
        self.fr_vec = np.zeros(shape=(self.neuron_ids.max()+self.neuron_ids.min()+1,\
                                      self.time_vec.size-1))
        print(self.neuron_ids)
                               
        for k_ in self.neuron_ids:
            tmp_spks = self.spk_data.get_group(k_).time.values
            self.fr_vec[k_, :] = np.histogram(tmp_spks, bins= self.time_vec)[0]
        self.fr_vec = self.fr_vec*1000/bin_size
        
        self.smooth_avg_fr()
        
    def smooth_avg_fr(self, win_size=20):
        
        print('\tspikefile_nest: Smoothing average firing rate,'+
              ' window={}ms ...\n'.format(win_size))
        
        window = np.ones(win_size)
        window = window/window.size
        
        self.fr_vec_smth = np.zeros_like(self.fr_vec)
        
        for k_ in self.neuron_ids:
            self.fr_vec_smth[k_, :] = np.convolve(self.fr_vec[k_, :],
                                                  window, mode='same')
        
    def calc_isi(self, stop_isi=100., bin_size=1.):
        
        print('\tspikefile_nest: Calculating ISI distribution,'+
              ' bin={}  & max(ISI)>={}'.format(bin_size, stop_isi))
        
        hist_edges = np.arange(start=0., stop=stop_isi, step=bin_size)
        self.hist_edges_isi = (hist_edges[:-1] + hist_edges[1:])/2
        self.hist_vals_isi = np.zeros(shape=((self.neuron_ids.max()+\
                                             self.neuron_ids.min()+1),\
                                             self.hist_edges_isi.size))
            
        self.cv = np.zeros(shape=(self.neuron_ids.max()+self.neuron_ids.min()+1))
            
        for k_ in self.neuron_ids:
            tmp_spks = self.spk_data.get_group(k_).time.values
            print(k_, tmp_spks.sort())
            diff = np.diff(np.sort(tmp_spks))
            self.cv[k_] = stats.variation(diff)
            self.hist_vals_isi[k_, :] = np.histogram(diff,
                                                     bins=hist_edges,
                                                     density=True)[0]
    
    def plot_avg_fr(self, fig_filename, frm='pdf'):
        
        print('\tspikefile_nest: Plotting average firing rate'+
              ' and saving it as {}.{}'.format(fig_filename, frm))
        
        if not hasattr(self, 'fr_vec'):
            self.calc_avg_fr()
        
        figfile_path = os.path.join(self.fig_path, fig_filename)
        '''
        fig, ax = plt.subplots()
        ax.plot(self.hist_edges, self.fr_vec.T)
        ax.set_ylabel('Firing rate (spk/s)')
        ax.set_xlabel('Time (ms)')
        fig.savefig(figfile_path+'.{}'.format(frm), format=frm)
        '''
        
        fig, ax = plt.subplots()
        neuron_ids = np.arange(self.neuron_ids.min(), self.neuron_ids.max()+1)
        im = ax.pcolor(self.hist_edges, neuron_ids, self.fr_vec_smth,
                       shading="auto", edgecolors='none')
        ax.set_ylabel('Neuron IDs')
        ax.set_xlabel('Time (ms)')
        # ax.set_xlim([0, 5000])
        plt.colorbar(im)
        fig.savefig(figfile_path+'_colorplot'+'.{}'.format(frm), format=frm)
        
        plt.close(fig)
        
    def plot_isi(self, fig_filename, frm='pdf'):
        
        print('\tspikefile_nest: Plotting ISI distribution'+
              ' and saving it as {}.{}'.format(fig_filename, frm))
        
        figfile_path = os.path.join(self.fig_path, fig_filename)
        
        fig, ax = plt.subplots()
        ax.plot(self.hist_edges_isi, self.hist_vals_isi.T)
        ax.set_ylabel('Probability')
        ax.set_xlabel('Interspike interval (ms)')
        fig.savefig(figfile_path+'.{}'.format(frm), format=frm)
        
        fig, ax = plt.subplots()
        neuron_ids = np.arange(self.neuron_ids.min(), self.neuron_ids.max()+1)
        ax.pcolormesh(self.hist_edges_isi, neuron_ids, self.hist_vals_isi)
        ax.set_ylabel('Probability')
        ax.set_xlabel('Interspike interval (ms)')
        fig.savefig(figfile_path+'_colorplot.{}'.format(frm), format=frm)
        
class actionvec():
    
    def __init__(self, data_path, filename, fig_path):
        
        self.file_path = os.path.join(data_path, filename)
        if not os.path.exists(self.file_path):
            print('Could not find {}. Check whether the data file exists' + \
                  ' and whether the path to the file is correct!'.format(filename))
        
        if not os.path.exists(fig_path):
            os.makedirs(fig_path)
        
        self.fig_path = fig_path
        
    def read_file(self):
        
        tmp_dat = pd.read_csv(self.file_path, sep='\t', names=['id', 'val'])
        self.units = tmp_dat.id.unique()
        tmp_list = []
        stp_size = 0.0001  
        grp_id = tmp_dat.groupby(by='id')
        self.time_vec = np.arange(0, grp_id.get_group(self.units[0])['val'].size*stp_size,
                             stp_size)
        self.action_mat = np.zeros(shape=(self.units.size, self.time_vec.size))
        for idx, u_id in enumerate(self.units):
            # tmp_list.append(grp_id.get_group(u_id)['val'].values)
            print(idx, grp_id.get_group(u_id)['val'].values.size)
            self.action_mat[idx][:grp_id.get_group(u_id)['val'].values.size] =\
                grp_id.get_group(u_id)['val'].values
        
    def plot(self, fig_filename):
        
        if not hasattr(self, 'action_mat'):
            self.read_file()     
        
        figfile_path = os.path.join(self.fig_path, fig_filename)
        
        fig, ax = plt.subplots()
        
        # im = ax.pcolor(self.hist_edges, neuron_ids, self.fr_vec,
        #                edgecolors='none')        
        
        im = ax.pcolor(self.time_vec, self.units, self.action_mat)
        ax.set_xlabel('Time (sample)')
        ax.set_ylabel('Neuron ID')
        plt.colorbar(im)
        fig.savefig(figfile_path+'_colorplot'+'.png', format='png')
            
class Weight():
    
    def __init__(self, data_path, filename, fig_path=None, times=[0]):
        
        print("Starting connections weights data from {} ...\n".format(filename))
        
        self.file_path = os.path.join(data_path, filename)
        self.data_path = data_path
        
        if not os.path.exists(self.file_path):
            print('Could not find {}. Check whether the data file exists' + \
                  ' and whether the path to the file is correct!'.format(filename))
        
        if fig_path is not None:
            if not os.path.exists(fig_path):
                os.makedirs(fig_path)
        
        self.fig_path = fig_path
        
        self.times = times
    
    def read_files(self):
        
        print('\tWeight: Reading weight file: {}\n'.format(self.file_path))

        data = pd.read_csv(self.file_path, sep='\t',
                           names=['pre', 'post', 'time', 'weight', 'N'])
        
        self.data = data.drop('N', axis=1)
        
        # self.data_grp = data.groupby(by=['pre', 'post'])
        self.get_init_ws()
        self.get_action_vecs()
        self.get_place_fields()
        
        w_min = data.weight.values.min()
        w_max = data.weight.values.max()
        self.w_range = np.array([w_min, w_max])
        
    def get_init_ws(self, filename='initial_weights.dat'):
        
        print('\tWeight: Getting initial weights ...\n')
        
        self.init_ws = pd.read_csv(os.path.join(self.data_path, filename),
                                   sep='\t')
    
    def get_action_vecs(self, filename='actionID_dir.dat'):
        
        print('\tWeight: Getting action vectors from {} ...\n'.format(filename))
        
        self.action_vecs = pd.read_csv(os.path.join(self.data_path, filename),
                                       sep='\t')
        
        self.post_ids = self.action_vecs.id.values
        self.action_dirs = self.action_vecs.to_numpy()[:, 1:].T

    def get_place_fields(self, filename='placeID_pos.dat'):
        
        print('\tWeight: Getting place fields from {} ...\n'.format(filename))
        
        self.place_fields = pd.read_csv(os.path.join(self.data_path, filename),
                                        sep='\t')
        
        self.pre_ids = self.place_fields.id.values
        self.place_locs = self.place_fields.to_numpy()[:, 1:]
        
        self.x_range = np.array([0, np.diff(np.unique(self.place_locs[:, 0]))[0]])
        self.y_range = np.array([0, np.diff(np.unique(self.place_locs[:, 1]))[0]])
        
    def plot_vector_field(self, fl_suffix='', frm='pdf'):
        
        for time in self.times:
            
            flname = 'vectorfield-weight-{:.0f}ms-{}.{}'.format(time, fl_suffix, frm)
            
            print('\tWeight: Plotting vector field for time {}'.format(time)+
              ' and saving it as {} ...\n'.format(flname))
            
            fig, ax = plt.subplots()
            
            vector_field = self.vector_field(time)
            
            ax.quiver(self.place_locs[:, 0], self.place_locs[:, 1], 
                  vector_field[0, :], vector_field[1, :],
                  scale_units='xy', angles='xy', scale=1)
            
            ax.set_xlim((self.place_locs[:, 0].min()-.5,
                         self.place_locs[:, 0].max()+.5))
            ax.set_xlim((self.place_locs[:, 1].min()-.5,
                         self.place_locs[:, 1].max()+.5))
            ax.set_xlabel('x (a.u.)')
            ax.set_ylabel('y (a.u.)')
            ax.set_title('t = {} ms'.format(time))
            
            fig.savefig(os.path.join(self.fig_path, flname), format=frm)
            plt.close(fig)
            
    def get_times_from_DA(self, dop_flname):
        
        print('\tWeight: Getting time points for vector fields'+
              ' from dopamine spikes stored in {} ...\n'.format(dop_flname))
        
        self.dopamine = spikefile_nest(self.data_path, dop_flname)
        
        try:
            self.dopamine.read_spike_files()
            dop_spks = self.dopamine.spk_data.get_group(0).time.values
            ids = np.hstack((np.where(np.abs(np.diff(dop_spks)-0.1)>1e-2)[0], -1))
            self.times = np.hstack((0, dop_spks[ids],
                                    dop_spks[ids]+10))
        except ValueError:
            print("Reward was not found in this session!")
    
    def vector_field(self, time):
        
        print('\tWeight: Computing weight matrix for vector field ...')
        
        if time == 0:
            
            W = self.get_init_weight_matrix(self.init_ws)
            
        else:
            
            if not hasattr(self, 'init_w_test'):
                self.get_init_weight_matrix(self.init_ws)
            
            W = self.get_weight_matrix(time)
            
        
        W = Weight.normalize(W, self.w_range)
        weight_field = self.action_dirs.dot(W)
        weight_field = Weight.normalize_vec(weight_field, self.x_range,
                                        self.y_range)
        
        return weight_field
    
    def get_update_times(self):
        # self.times = [0, 10000]
        
        self.plot_vector_field()
        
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
                self.init_w_mat[id_po, id_pr] = W.weight.values[
                    (W['post']==post) & (W['pre']==pre)][0]
                
        return self.init_w_mat
    
    @staticmethod
    def normalize(var, var_range):
        min_ = var_range[0]
        max_ = var_range[1]
        return (var - min_)/(max_ - min_)
    
    @staticmethod
    def normalize_vec(var, rangex, rangey):
        var = var/var.max()
        min_ = rangex[0]
        max_ = rangex[1]
        var[0, :] = var[0, :]*(max_ - min_)
        min_ = rangey[0]
        max_ = rangey[1]
        var[1, :] = var[1, :]*(max_ - min_)
        return var
    
class MultipleAnalysis():
    
    def __init__(self, path_dict={'nest_data_path': '', 'other_data_path': ''},
                 flname_dict={'place': '', 'action': '', 'loc': '',
                              'weight': '', 'dopamine': ''},
                 fig_path=''):
        
        self.weight = Weight(data_path=path_dict['nest_data_path'],
                             filename=flname_dict['weight'],
                             fig_path=fig_path)
        
        self.action = spikefile_nest(path_dict['nest_data_path'],
                                     flname_dict['action'],
                                     fig_path=fig_path)
        
        self.place = spikefile_nest(path_dict['nest_data_path'],
                                    flname_dict['place'],
                                    fig_path=fig_path)
        
        self.dopamine = spikefile_nest(path_dict['nest_data_path'],
                                       flname_dict['dopamine'])
        
        self.pos = posfile_adapter(path_dict['other_data_path'],
                                   flname_dict['loc'],
                                   fig_path=fig_path)
        
        self.fig_path = fig_path
        
        self.max_num_anims_per_session = 5
        
        self.action.calc_avg_fr()
        self.place.calc_avg_fr()
        self.weight.read_files()
        self.pos.read_pos_file()
    
    def anim_init(self):
        
        st_time = self.time_bins[0]
        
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
                                              scale=1)
        
        # self.action_pcolor = self.ax[0, 1].pcolor()
        fr_range = (self.action.fr_vec_smth.min(), self.action.fr_vec_smth.max())
        
        fr_mat = self.action.fr_vec_smth[:, (self.action.hist_edges>=st_time) & \
                                            (self.action.hist_edges<st_time+self.frame_dur_fr)]
            
        time_vec = self.action.hist_edges[(self.action.hist_edges>=st_time) & \
                                          (self.action.hist_edges<st_time+self.frame_dur_fr)]
        time_vec -= st_time
            
        neuron_ids = np.arange(self.action.neuron_ids.min(),
                               self.action.neuron_ids.max()+1)
            
        self.action_pcolor = self.ax[0, 1].pcolormesh(time_vec, neuron_ids, fr_mat,
                                                      edgecolors=None,
                                                      vmin=fr_range[0],
                                                      vmax=fr_range[1])
        plt.colorbar(self.action_pcolor, ax=self.ax[0, 1])
        
        fr_range = (self.place.fr_vec_smth.min(), self.place.fr_vec_smth.max())
        
        fr_mat = self.place.fr_vec_smth[:, (self.place.hist_edges>=st_time) & \
                                           (self.place.hist_edges<st_time+self.frame_dur_fr)]
            
        time_vec = self.place.hist_edges[(self.place.hist_edges>=st_time) & \
                                         (self.place.hist_edges<st_time+self.frame_dur_fr)]
        time_vec -= st_time
            
        neuron_ids = np.arange(self.place.neuron_ids.min(),
                               self.place.neuron_ids.max()+1)
            
        self.place_pcolor = self.ax[1, 1].pcolormesh(time_vec, neuron_ids, fr_mat,
                                                    edgecolors=None,
                                                    vmin=fr_range[0],
                                                    vmax=fr_range[1])
        plt.colorbar(self.place_pcolor, ax=self.ax[1, 1])
            
    def update(self, cnt):
        
        sys.stdout.write('\r{:.1f}%'.format(cnt/self.nframes*100))
        sys.stdout.flush()
        T = self.time_bins[cnt]
        
        self.fig.suptitle('Time = {} ms'.format(T))
        
        
        if (cnt == 0) | (cnt==self.nframes-1):
            weight_field = self.weight.vector_field(time = T)
            self.vec_field.set_UVC(weight_field[0, :],
                                   weight_field[1, :])
            self.ax[1, 0].set_title('Update at {} ms'.format(T))
        
        self.dot_pos.set_data(self.pos.pos_xy[abs(self.pos.pos_time-T)<1e-2, 0],
                              self.pos.pos_xy[abs(self.pos.pos_time-T)<1e-2, 1])
        
        if cnt!=0:
            
            self.line_pos.set_data(self.pos.pos_xy[(self.pos.pos_time <= T) &
                                                   (self.pos.pos_time >=self.time_bins[0]), 0],
                                   self.pos.pos_xy[(self.pos.pos_time <= T) &
                                                   (self.pos.pos_time >=self.time_bins[0]), 1])
            
            if (T-self.time_bins[0])>self.frame_dur_fr:
            
                fr_mat = self.action.fr_vec_smth[:, (self.action.hist_edges>=T-self.frame_dur_fr) & \
                                                      (self.action.hist_edges<T)]
                                            
                self.action_pcolor.set_array(fr_mat.ravel())
                
                fr_mat = self.place.fr_vec_smth[:, (self.place.hist_edges>=T-self.frame_dur_fr) & \
                                                    (self.place.hist_edges<T)]
                                            
                self.place_pcolor.set_array(fr_mat.ravel())
            
        
        return self.line_pos, self.dot_pos, self.vec_field, self.action_pcolor, self.place_pcolor
        
    def animate(self, frame_dur=50, mov_st_time=0, mov_end_time=10e3,
                frame_dur_fr=500, bin_size=1, fl_suffix=''):

        self.frame_dur = frame_dur
        self.frame_dur_fr = frame_dur_fr
                
        Writer = animation.writers['ffmpeg']
        writer = Writer(fps=15, metadata=dict(artist='Nejad'), bitrate=1800)
        
        # self.action.calc_avg_fr(bin_size=bin_size)
        # self.place.calc_avg_fr(bin_size=bin_size)
        # self.weight.read_files()
        # self.pos.read_pos_file()
        
        self.time_bins = np.hstack((np.arange(mov_st_time, mov_end_time, frame_dur),
                                    mov_end_time))
        
        self.nframes = self.time_bins.size
        
        self.fig, self.ax = plt.subplots(nrows=2, ncols=2)
        # print(mov_st_time)
        self.anim_init()
        
        anim = animation.FuncAnimation(self.fig, self.update,
                                       frames=self.nframes, interval=50,
                                       blit=False, repeat=False)
        
        anim.save(os.path.join(self.fig_path, 'pos-vecfield-frs-{}.mp4'.format(fl_suffix)),
                  writer=writer)
        
        plt.close(self.fig)
        
    def animate_tr_by_tr_DA(self, frame_dur=100):
                
        self.dopamine.read_spike_files()
        dop_spks = self.dopamine.spk_data.get_group(0).time.values
        ids = np.hstack((np.where(np.abs(np.diff(dop_spks)-0.1)>1e-2)[0], -1))
        reward_times_end = np.hstack((dop_spks[ids], self.pos.pos_time[-1]))
        reward_times_st  = np.hstack((0, dop_spks[ids]))
            
        for idx, ts in enumerate(reward_times_st):
            
            print('\nRendering animation for trial #{} distinguished by DA spike times'.format(idx+1))
            
            self.animate(frame_dur=frame_dur, mov_st_time=ts,
                         mov_end_time=reward_times_end[idx],
                         fl_suffix='DA_spk-tr{}'.format(idx+1))
            
    def animate_tr_by_tr_loc(self, frame_dur=100, summary=True):
        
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
            
            self.animate(frame_dur=frame_dur, mov_st_time=ts,
                         mov_end_time=end_times[idx],
                         fl_suffix='locfl-tr{}'.format(idx+1))
            
    def plot_rat_pos_tr_by_tr_loc(self, fl_suffix='line', frm='pdf'):
        
        init_pos = np.where((self.pos.pos_xy[:, 0] == 0) &\
                            (self.pos.pos_xy[:, 1] == 0))[0]
            
        init_pos_ex_begin = self.pos.pos_time[init_pos[1:][np.diff(init_pos)>1]]
        
        end_times = np.hstack((init_pos_ex_begin, self.pos.pos_time[-1]))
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
            
            ax.set_xlabel('x (a.u.)')
            ax.set_ylabel('y (a.u.)')
            ax.legend()
            fig.savefig(os.path.join(self.fig_path,
                                     'ratpos-{:s}-tr{:d}.{}'.format(fl_suffix,
                                                                    idx+1,
                                                                    frm)),
                        format=frm)
            plt.close(fig)
            
class BehavioralPerformance():

    def __init__(self, path_dict={'nest_data_path': '', 'other_data_path': ''},
                 flname_dict={'loc': '', 'dopamine': ''},
                 fig_path=''):
        self.dopamine = spikefile_nest(path_dict['nest_data_path'],
                                       flname_dict['dopamine'])
        
        self.pos = posfile_adapter(path_dict['other_data_path'],
                                   flname_dict['loc'],
                                   fig_path=fig_path)
        
        self.fig_path = fig_path
        self.data_path = path_dict['other_data_path']
        self.pos.read_pos_file()
        
        try:
            self.dopamine.read_spike_files()
        except ValueError:
            print("Reward was not found!")
        
    def extract_trs_DA(self):
        
        dop_spks = self.dopamine.spk_data.get_group(0).time.values
        ids = np.hstack((np.where(np.abs(np.diff(dop_spks)-0.1)>1e-2)[0], -1))
        reward_times_end = np.hstack((dop_spks[ids], self.pos.pos_time[-1]))
        reward_times_st  = np.hstack((0, dop_spks[ids]))
        
        return reward_times_st, reward_times_end
        
    def extract_trs_locfl(self):
        
        init_pos = np.where((self.pos.pos_xy[:, 0] == 0) &\
                            (self.pos.pos_xy[:, 1] == 0))[0]
            
        init_pos_ex_begin = self.pos.pos_time[init_pos[1:][np.diff(init_pos)>1]]
        
        end_times = np.hstack((init_pos_ex_begin, self.pos.pos_time[-1]))
        start_times = np.hstack((0.0, init_pos_ex_begin))
        
        return start_times, end_times
        
        # self.tr_duration = end_times - start_times
        
        # self.tr_length = np.zeros_like(start_times)
        
        # for i in range(reward_times_end.size):
        #     self.tr_length[i] = self.get_tr_length(reward_times_st[i],
        #                                               reward_times_end[i])
        
    def get_tr_length(self, start, end):
        
        time_int_bin = (self.pos.pos_time >= start) & (self.pos.pos_time < end)
        
        x_tmp = self.pos.pos_xy[time_int_bin, 0]
        y_tmp = self.pos.pos_xy[time_int_bin, 1]
        
        return np.sqrt(np.diff(x_tmp)**2 + np.diff(y_tmp)**2).sum()
        
    def get_performance(self, func):
        
        start, end = func()
        
        self.tr_duration = end - start
        
        self.tr_length = np.zeros_like(start)
        
        self.trs = np.arange(start.size)
        
        for i in range(start.size):
            self.tr_length[i] = self.get_tr_length(start[i], end[i])
            self.tr_duration = end - start
            
    def plot_performance(self, fl_suffix='', frm='pdf'):
        
        if not hasattr(self, 'tr_duration'):
            print('Run get_performance first!')
        
        fig, ax = plt.subplots(nrows=2, ncols=1, sharex=True)
        
        ax[0].bar(self.trs, self.tr_duration)
        ax[1].bar(self.trs, self.tr_length)
        
        ax[1].set_xlabel('Trial #')
        ax[0].set_ylabel('Trial duration (ms)')
        ax[1].set_ylabel('Trial length (a.u.)')
        
        fig.savefig(os.path.join(self.fig_path,
                                 'performance-{}.{}'.format(fl_suffix, frm)),
                    format=frm)
        stacked_data = pd.DataFrame(np.hstack((self.trs.reshape(-1, 1),
                                               self.tr_duration.reshape(-1, 1),
                                               self.tr_length.reshape(-1, 1))),
                                    columns = ['trial', 'duration', 'distance'])
        stacked_data.to_csv(os.path.join(self.data_path, 'behvavior_data.txt'))
        
        plt.close(fig)

class BP_comparison():
    
    def __init__(self, data_path, flname = 'data_paths.json'):
        
        with open(os.path.join(data_path, flname)) as fl:
            paths_dict = json.load(fl)
        
        self.paths = paths_dict['data_path']
        
    def read_behavior_analysis_files(self, flname = 'behvavior_data.txt'):
        
        self.all_bh_data = pd.DataFrame()
        self.agent_ids = np.zeros(len(self.paths))
        
        for i, path in enumerate(self.paths):
            
            agent_id = int(path.split('tr')[-1])
            self.agent_ids[i] = agent_id
            
            tmp = pd.read_csv(os.path.join(path, flname))  
            tmp = tmp.drop(labels=['Unnamed: 0'], axis=1)
            tmp = tmp.astype({'trial': int})
            tmp.insert(loc=0, column='agent',
                       value=agent_id*np.ones(tmp.shape[0]).astype(int))
            
            self.all_bh_data = pd.concat((self.all_bh_data, tmp.copy()), axis=0)
            
        self.grp_bh_data = self.all_bh_data.groupby(by='agent')
            
    def get_success_stats(self):
        
        self.num_success = np.zeros_like(self.agent_ids)
        self.med_time_to_reward = np.zeros_like(self.agent_ids)
        self.med_dist_to_reward = np.zeros_like(self.agent_ids)
        self.mean_time_to_reward = np.zeros_like(self.agent_ids)
        self.mean_dist_to_reward = np.zeros_like(self.agent_ids)
        
        for i, a_id in enumerate(self.agent_ids):
            
            self.num_success[i] = self.grp_bh_data.get_group(a_id).trial.max()
            self.med_time_to_reward[i] = self.grp_bh_data.get_group(a_id).duration.median()
            self.med_dist_to_reward[i] = self.grp_bh_data.get_group(a_id).distance.median()
            self.mean_time_to_reward[i] = self.grp_bh_data.get_group(a_id).duration.mean()
            self.mean_dist_to_reward[i] = self.grp_bh_data.get_group(a_id).distance.mean()
            
        self.total_num_success = self.num_success.sum()
            
        return self.agent_ids, self.num_success
        
    def plot_success(self, ax, label, var, sort=False, sort_by=None):
        
        # if not hasattr(self, 'num_success'):
        #     self.get_success_stats()
            
        if sort & (sort_by is None):         
            Var = np.sort(var)[::-1]
        elif sort & (sort_by is not None):
            Var = var[np.argsort(sort_by)[::-1]]
        else:           
            Var = var
        
        ax.plot(self.agent_ids, Var, label=label)
        
class representation_vis():
    
    def __init__(self, data_path, flname, fig_path):
        
        with open(os.path.join(data_path, flname)) as fl:
            self.cell_centers = np.array(json.load(fl))
            
        with open(os.path.join(data_path, "network_params_spikingnet.json")) as fl:
            tmp_dict = json.load(fl)
            self.fr_max = tmp_dict["place"]["spatial_prop"]["max_fr"]
            self.representation_type = tmp_dict['place']['representation_type']
            
        self.fig_path = fig_path
        
        if not os.path.exists(fig_path):
            os.makedirs(fig_path)
            
        self.fig_path_sub = os.path.join(fig_path, "individual-fields")
        
        if not os.path.exists(self.fig_path_sub):
            os.makedirs(self.fig_path_sub)
    
    def compute_grid_firingfield(self, pars):
        
        '''
        pars[0]: horizontal offset of the grid
        pars[1]: vertical offset of the grid
        pars[2]: Lambda parameter
        pars[3]: kappa parameter
        '''
        
        i_ = np.arange(0, 3)
        field = np.zeros((self.x.size, self.y.size))
        for xi, x in enumerate(self.x):
            for yi, y in enumerate(self.y):
                X = np.array([x, y])
                X0 = np.array([pars[0], pars[1]])
                omega = 2*np.pi/(np.sin(np.pi/3)*pars[2])
                phil = -np.pi/6 + i_*np.pi/3
                kl = np.array([np.cos(phil), np.sin(phil)]).T
                S = self.fr_max*np.exp(pars[3]*(np.sum(np.cos(omega*np.dot(kl, X-X0))) - 3)/3)
                field[xi, yi] = S
                
        return field
    
    def compute_place_firingfield(self, pars):
        
        '''
        pars[0]: horizontal offset of the grid
        pars[1]: vertical offset of the grid
        pars[2]: standard deviation (horizontal)
        pars[3]: standard devitaion (vertical)
        '''
        
        field = np.zeros((self.x.size, self.y.size))
        for xi, x in enumerate(self.x):
            for yi, y in enumerate(self.y):
                i = ((x-pars[0])/pars[2])**2
                j = ((y-pars[1])/pars[3])**2
                field[xi, yi] = np.exp(-(i+j)/2)*self.fr_max
                
        return field
    
    def plot_firing_maps(self, fl_suffix='', frm='pdf',
                         save=True, plot_inds=True):
        
        # self.x = np.linspace(self.cell_centers[:, 0].min() - 0.2,
        #                      self.cell_centers[:, 0].max() + 0.2, 100)
        # self.y = np.linspace(self.cell_centers[:, 1].min() - 0.2,
        #                      self.cell_centers[:, 1].max() + 0.2, 100)
        
        self.x = np.linspace(-1.2 - 0.2,
                             1.2 + 0.2, 100)
        self.y = np.linspace(-1.2 - 0.2,
                             1.2 + 0.2, 100)
        
        sum_field = np.zeros((self.x.size, self.y.size))
        
        fig_filepath = os.path.join(self.fig_path, "firing-field")
        fig_filepath_sub = os.path.join(self.fig_path_sub, "firing-field")
        
        for i, center in enumerate(self.cell_centers):
            
            if self.representation_type == 'grid':
                field = self.compute_grid_firingfield(center)
            elif self.representation_type == 'place':
                field = self.compute_place_firingfield(center)
            
            sum_field += field
            
            if plot_inds:
                fig, ax = plt.subplots()
                im = ax.pcolor(self.x, self.y, field, edgecolors='none')
                ax.set_ylabel('x (a.u.)')
                ax.set_xlabel('y (a.u.)')
                # ax.set_xlim([0, 5000])
                plt.colorbar(im)
                fig.savefig(fig_filepath_sub+'-unit{}.{}'.format(i, frm), format=frm)
                
                plt.close(fig)
            
        fig, ax = plt.subplots()
        im = ax.pcolor(self.x, self.y, sum_field, edgecolors='none')
        ax.set_ylabel('x (a.u.)')
        ax.set_xlabel('y (a.u.)')
        # ax.set_xlim([0, 5000])
        plt.colorbar(im)
        if save:
            fig.savefig(fig_filepath+"-{}.{}".format(fl_suffix, frm), format=frm)
            plt.close(fig)
        else:
            pass

'''
class Analysis():
    
    def __init__(self, net_obj):
        
        self.data_path = net_obj.data_path
        self.fig_path = net_obj.fig_path
        self.pop_dict = net_obj.pop_dict
        self.pops = net_obj.pop_dict.keys()
        self.bin_width = 50.0
        self.ms_scale = 1000.0
        self.net_obj = net_obj
        
    def read_spike_files(self):
        
        self.data_dic = {}
        
        for pop in self.pop_dict:
            self.data_dic[pop] = {}
            
            self.data_dic[pop]['df'] = pd.DataFrame()
            self.data_dic[pop]['min_id'] = min(self.pop_dict[pop]['ids'])
            self.data_dic[pop]['num_neurons'] = len(self.pop_dict[pop]['ids'])
            
        for pop in self.pops:
                
            for fl in os.listdir(self.data_path):    
                
                if fl.endswith('.gdf') & fl.startswith(pop):
                    
                    tmp_df = pd.read_csv(os.path.join(self.data_path, fl),
                                         sep='\t',
                                         names=['id', 'time', 'none'])
                    self.data_dic[pop]['df'] = \
                    pd.concat((self.data_dic[pop]['df'],
                               tmp_df.drop(columns='none')),
                               ignore_index=True)
            self.data_dic[pop]['max_fr_time'] = \
            self.data_dic[pop]['df']['time'].max()
                    
#        return self.data_dic
    
    def plot_raster_avgfr(self, fl_suffix='', frm='pdf'):
        
        if not hasattr(self, 'data_dic'):
            self.read_spike_files()
        
        for pop in self.data_dic.keys():
            
            df = self.data_dic[pop]['df']
            df['id'] = df['id'] - self.data_dic[pop]['min_id']
            
            fig, ax = plt.subplots(nrows=2, ncols=1, sharex=True)
            
            if not df.empty:
                df.plot(ax=ax[0], x='time', y='id', legend=False,
                        **{'marker': '|',
                           'linestyle': ' '})
                self.compute_avgrf(pop)
                
                ax[1].plot(self.data_dic[pop]['time_bin_vec'],
                           self.data_dic[pop]['avgfr'])
            
            ax[1].set_xlabel('Time (ms)')
            ax[0].set_ylabel('Neuron ID')
            ax[1].set_ylabel('Firing rate (Hz)')
            ax[0].set_title(pop)
            
            fig.savefig(os.path.join(self.fig_path, pop)+fl_suffix+'.'+frm,
                        format=frm)
            plt.close(fig)
            
    def plot_rat_pos(self, fl_suffix='', frm='pdf'):
        
        rat_pos = np.array(self.net_obj.rat_pos_all)
        fig, ax = plt.subplots()
        ax.plot(rat_pos[:, 0], rat_pos[:, 1],
                color='blue', label='traversed path')
        ax.plot(rat_pos[0, 0], rat_pos[0, 1], marker='o',
                color='green', label='initial position')
        ax.plot(rat_pos[-1, 0], rat_pos[-1, 1], marker='o',
                color='red', label='final position')
        ax.set_xlim((self.net_obj.xmin, self.net_obj.xmax))
        ax.set_ylim((self.net_obj.ymin, self.net_obj.ymax))
        ax.set_xlabel('x (a.u.)')
        ax.set_ylabel('y (a.u.)')
        ax.legend()
        fig.savefig(os.path.join(self.fig_path, 'ratpos-')+fl_suffix+'.'+frm,
                        format=frm)
        plt.close(fig)
        
    def plot_rat_pos_arrow(self, fl_suffix='', frm='pdf'):
        
        rat_pos = np.array(self.net_obj.rat_pos_all)
        fig, ax = plt.subplots()
        ax.plot(rat_pos[:, 0], rat_pos[:, 1],
                color='blue', label='traversed path')
        ax.quiver(rat_pos[:-1, 0], rat_pos[:-1, 1], 
                  rat_pos[1:, 0] - rat_pos[:-1, 0],
                  rat_pos[1:, 1] - rat_pos[:-1, 1],
                  scale_units='xy', angles='xy', scale=1)
        ax.plot(rat_pos[0, 0], rat_pos[0, 1], marker='o',
                color='green', label='initial position')
        ax.plot(rat_pos[-1, 0], rat_pos[-1, 1], marker='o',
                color='red', label='final position')
        ax.set_xlim((self.net_obj.xmin, self.net_obj.xmax))
        ax.set_ylim((self.net_obj.ymin, self.net_obj.ymax))
        ax.set_xlabel('x (a.u.)')
        ax.set_ylabel('y (a.u.)')
        ax.legend()
        fig.savefig(os.path.join(self.fig_path, 'ratpos-')+fl_suffix+'.pdf',
                        format=frm)
        plt.close(fig)
            
    def compute_avgrf(self, pop):
        
        bins = self.set_bins(pop)
        
        cnt = np.histogram(self.data_dic[pop]['df']['time'].values, bins)[0]
        cnt = cnt/(self.data_dic[pop]['num_neurons']*self.bin_width)*self.ms_scale
        self.data_dic[pop]['avgfr'] = cnt
            
    def set_bins(self, pop):
        
        bin_vec = \
        np.arange(0, self.data_dic[pop]['max_fr_time'], self.bin_width)
        bin_vec_plot = bin_vec + self.bin_width/2
        self.data_dic[pop]['time_bin_vec'] = bin_vec_plot[:-1]
        
        return bin_vec
            
    def histc(vals, edges, num_neurons):
        cnt = np.histogram(vals, bins=edges)[0]
        return cnt/(num_neurons*np.diff(edges)[0])
'''