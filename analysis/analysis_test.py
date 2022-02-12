#!/usr/bin/env python3

from analysis import spikefile_nest as spk
from analysis import posfile_json as pos
from analysis import actionvec as act
from analysis import Weight as W
from analysis import MultipleAnalysis as MA
from analysis import BehavioralPerformance as BP
from analysis import representation_vis as RV

import matplotlib.pyplot as plt
import numpy as np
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

repres_vis = RV(os.path.join(*net_dict['data_path'].split('/')[0:-1]),
                flname='grid_pos.json', fig_path=fig_p)
repres_vis.plot_firing_maps(frm='png')

pos_obj = pos(data_path='../openfield', filename='report_det.dat',
              fig_path=fig_p)
pos_obj.read_pos_file()
# pos_obj.save_movie_hr_highs_hdf()
pos_obj.plot_rat_pos(frm='png')

# pos_obj.plot_rat_pos_arrow(frm='png')
# pos_obj.plot_dir_dist_nonzero(frm='png')

# # pos_obj.plot_pos_action(frm='png', path_dic={'data_path': net_dict['data_path'],
# #                                               'filename': 'action-0.gdf'})

# # act_obj = act(data_path='../openfield', filename='action_traces.dat',
# #               fig_path=fig_p)
# # act_obj.plot(fig_filename='action_vecs')
'''
w_obj = W(data_path=net_dict['data_path'], filename='place-0.csv',
              fig_path=fig_p, times = np.arange(0, 11e3, .5e3))
w_obj.read_files()
#w_obj.plot_vector_field(frm='png')

'''
animation = MA({'nest_data_path': net_dict['data_path'],
                'other_data_path': net_dict['data_path']},
                {'place': 'place-0.gdf', 'action': 'action-0.gdf',
                'weight': 'place-0.csv', 'loc': 'agents_location.dat',
                'dopamine': 'dopamine-0.gdf'},
                fig_path = fig_p)
animation.animate_tr_by_tr_loc(frame_dur=20)
animation.plot_rat_pos_tr_by_tr_loc()

#

beh_obj = BP({'nest_data_path': net_dict['data_path'],
              'other_data_path': net_dict['data_path']},
               {'loc': 'agents_location.dat',
                'dopamine': 'dopamine-0.gdf'},
                fig_path = fig_p)
beh_obj.get_performance(beh_obj.extract_trs_locfl)
beh_obj.plot_performance()
