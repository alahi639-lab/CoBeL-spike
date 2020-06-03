#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Apr  7 11:46:18 2020

@author: Mohammad
"""

from analysis import spikefile_nest as spk
from analysis import posfile_json as pos
from analysis import actionvec as act
from analysis import Weight as W

import json
import os

with open('../openfield/sim_params.json', 'r') as fl:
    net_dict = json.load(fl)

seed = net_dict['master_rng_seed']
fig_p = os.path.join(*net_dict['data_path'].split('/')[0:-1],
                     'fig-{}/'.format(seed))

spk_obj = spk(data_path=net_dict['data_path'], filename='place-0.gdf',
              fig_path=fig_p)
spk_obj.read_spike_files()
spk_obj.plot_avg_fr(fig_filename='place', frm='png')

spk_obj = spk(data_path=net_dict['data_path'], filename='action-0.gdf',
              fig_path=fig_p)
spk_obj.read_spike_files()
spk_obj.plot_avg_fr(fig_filename='action', frm='png')

pos_obj = pos(data_path='../openfield', filename='report_det.dat',
              fig_path=fig_p)
pos_obj.read_pos_file()
# pos_obj.save_movie_hr_highs_hdf()
pos_obj.plot_rat_pos(frm='png')
pos_obj.plot_rat_pos_arrow(frm='png')
pos_obj.plot_dir_dist_nonzero(frm='png')


pos_obj.plot_pos_action(frm='png', path_dic={'data_path': net_dict['data_path'],
                                              'filename': 'action-0.gdf'})

# act_obj = act(data_path='../openfield', filename='action_traces.dat',
#               fig_path=fig_p)
# act_obj.plot(fig_filename='action_vecs')

w_obj = W(data_path=net_dict['data_path'], filename='place-0.csv',
              fig_path=fig_p, times = [0, 1.3e3, 1.4e3, 1.5e3,
                                       38e3, 38.5e3, 39e3, 40e3])
w_obj.read_files()
w_obj.plot_vector_field(frm='png')