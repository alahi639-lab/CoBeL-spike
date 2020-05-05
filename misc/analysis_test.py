#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Apr  7 11:46:18 2020

@author: Mohammad
"""

from analysis import spikefile_nest as spk
from analysis import posfile_json as pos
from analysis import actionvec as act
import json
import os

with open('../openfield/sim_params.json', 'r') as fl:
    net_dict = json.load(fl)
    
seed = net_dict['master_rng_seed']
fig_p = os.path.join(*net_dict['data_path'].split('/')[0:-1],
                     'fig-{}/'.format(seed))

spk_obj = spk(data_path=net_dict['data_path'], filename='place-924-0.gdf',
              fig_path=fig_p)
spk_obj.read_spike_files()
spk_obj.plot_avg_fr(fig_filename='place')

spk_obj = spk(data_path=net_dict['data_path'], filename='action-925-0.gdf',
              fig_path=fig_p)
spk_obj.read_spike_files()
spk_obj.plot_avg_fr(fig_filename='action')

pos_obj = pos(data_path='../openfield', filename='report_det.dat',
              fig_path=fig_p)
pos_obj.read_pos_file()
# pos_obj.save_movie_hr_highs_hdf()
pos_obj.plot_rat_pos()
pos_obj.plot_rat_pos_arrow()
pos_obj.plot_dir_dist_nonzero()

# act_obj = act(data_path='../openfield', filename='action_traces.dat',
#               fig_path=fig_p)
# act_obj.plot(fig_filename='action_vecs')