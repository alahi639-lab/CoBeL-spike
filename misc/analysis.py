#!/usr/bin/env python3
"""
Created on Wed Nov 27 08:33:00 2019

@author: mohagmnr
"""

import matplotlib.pyplot as plt
from matplotlib import cm
import numpy as np
from scipy import stats
import pandas as pd
import os

class posfile_json():
    
    def __init__(self, data_path, filename, fig_path):
        
        self.file_path = os.path.join(data_path, filename)
        if not os.path.exists(self.file_path):
            print('Could not find {}. Check whether the data file exists' + \
                  ' and whether the path to the file is correct!'.format(filename))
        self.fig_path = fig_path
        # self.bin_width = 50.0
        # self.ms_scale = 1000.0
        
    def read_pos_file(self):
        
        tmp = pd.read_json(self.file_path)
        self.pos_data = tmp.loc['obervation']
        
    def plot_rat_pos(self, fl_suffix='line'):
        
        if not hasattr(self, 'pos_data'):
            self.read_pos_file()
        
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
            ax.legend()
            fig.savefig(os.path.join(self.fig_path,
                                     'ratpos-{:s}-tr{:d}.pdf'.format(fl_suffix, ind+1)),
                        format='pdf')
            plt.close(fig)
            
    def plot_rat_pos_arrow(self, fl_suffix='arrow'):
        
        if not hasattr(self, 'pos_data'):
            self.read_pos_file()
        
        for ind, p_data in enumerate(self.pos_data):
        
            rat_pos = np.array(p_data)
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
            # ax.set_xlim((self.net_obj.xmin, self.net_obj.xmax))
            # ax.set_ylim((self.net_obj.ymin, self.net_obj.ymax))
            ax.set_xlabel('x (a.u.)')
            ax.set_ylabel('y (a.u.)')
            ax.legend()
            fig.savefig(os.path.join(self.fig_path,
                                     'ratpos-{:s}-tr{:d}.pdf'.format(fl_suffix, ind+1)),
                        format='pdf')
            plt.close(fig)

class spikefile_nest():
    
    def __init__(self, data_path, filename, fig_path):
        
        self.file_path = os.path.join(data_path, filename)
        if not os.path.exists(self.file_path):
            print('Could not find {}. Check whether the data file exists' + \
                  ' and whether the path to the file is correct!'.format(filename))
            
        self.fig_path = fig_path
        self.bin_width = 50.0
        self.ms_scale = 1000.0
        
    def read_spike_files(self):
        
        spk_data = pd.read_csv(self.file_path, sep='\t',
                               names=['id', 'time'],
                               index_col=False)
        spk_data.id = spk_data.id - spk_data.id.min()
        grp = spk_data.groupby(by='id')
        
        self.neuron_ids = np.sort(spk_data.id.unique())
        self.spk_data = grp
        self.max_time = spk_data.time.values.max()
        
    def calc_avg_fr(self, bin_size=50):
        
        self.time_vec = np.arange(start=0., stop=self.max_time, step=bin_size)
        self.hist_edges = (self.time_vec[:-1] + self.time_vec[1:])/2
        self.fr_vec = np.zeros(shape=(self.neuron_ids.max()+self.neuron_ids.min()+1,\
                                      self.time_vec.size-1))
        print(self.neuron_ids)
                               
        for k_ in self.neuron_ids:
            tmp_spks = self.spk_data.get_group(k_).time.values
            self.fr_vec[k_, :] = np.histogram(tmp_spks, bins= self.time_vec)[0]
        self.fr_vec = self.fr_vec*1000/bin_size
        
    def calc_isi(self, stop_isi=100., bin_size=1.):
        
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
    
    def plot_avg_fr(self, fig_filename):
        
        if not hasattr(self, 'fr_vec'):
            self.calc_avg_fr()
        
        figfile_path = os.path.join(self.fig_path, fig_filename)
        
        fig, ax = plt.subplots()
        ax.plot(self.hist_edges, self.fr_vec.T)
        ax.set_ylabel('Firing rate (spk/s)')
        ax.set_xlabel('Time (ms)')
        fig.savefig(figfile_path+'.pdf', format='pdf')
        
        
        fig, ax = plt.subplots()
        neuron_ids = np.arange(self.neuron_ids.min(), self.neuron_ids.max()+1)
        im = ax.pcolor(self.hist_edges, neuron_ids, self.fr_vec,
                       edgecolors='none')
        ax.set_ylabel('Neuron IDs')
        ax.set_xlabel('Time (ms)')
        plt.colorbar(im)
        fig.savefig(figfile_path+'_colorplot'+'.pdf', format='pdf')
        
    def plot_isi(self, fig_filename):
        
        figfile_path = os.path.join(self.fig_path, fig_filename)
        
        fig, ax = plt.subplots()
        ax.plot(self.hist_edges_isi, self.hist_vals_isi.T)
        ax.set_ylabel('Probability')
        ax.set_xlabel('Interspike interval (ms)')
        fig.savefig(figfile_path+'.pdf', format='pdf')
        
        fig, ax = plt.subplots()
        neuron_ids = np.arange(self.neuron_ids.min(), self.neuron_ids.max()+1)
        ax.pcolormesh(self.hist_edges_isi, neuron_ids, self.hist_vals_isi)
        ax.set_ylabel('Probability')
        ax.set_xlabel('Interspike interval (ms)')
        fig.savefig(figfile_path+'_colorplot'+'.pdf', format='pdf')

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
    
    def plot_raster_avgfr(self, fl_suffix=''):
        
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
            
            fig.savefig(os.path.join(self.fig_path, pop)+fl_suffix+'.pdf',
                        format='pdf')
            plt.close(fig)
            
    def plot_rat_pos(self, fl_suffix=''):
        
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
        fig.savefig(os.path.join(self.fig_path, 'ratpos-')+fl_suffix+'.pdf',
                        format='pdf')
        plt.close(fig)
        
    def plot_rat_pos_arrow(self, fl_suffix=''):
        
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
                        format='pdf')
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
    
