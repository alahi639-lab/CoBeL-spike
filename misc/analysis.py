#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Nov 27 08:33:00 2019

@author: mohagmnr
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import os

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