#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Apr  7 11:46:18 2020

@author: Mohammad
"""

from analysis import spikefile_nest as spk
from analysis import posfile_json as pos
spk_obj = spk(data_path='../data', filename='place-924-0.gdf', fig_path='../data/fig/')
spk_obj.read_spike_files()
spk_obj.plot_avg_fr(fig_filename='place')

# pos_obj = pos(data_path='../data', filename='report.json', fig_path='../data/fig/')
# pos_obj.plot_rat_pos()
# pos_obj.plot_rat_pos_arrow()