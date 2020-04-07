#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Apr  7 11:46:18 2020

@author: Mohammad
"""

from analysis import spikefile_nest as spk
spk_obj = spk(data_path='../data', filename='receive-078-0.spikes', fig_path='../data/fig/')
spk_obj.read_spike_files()
spk_obj.calc_isi()