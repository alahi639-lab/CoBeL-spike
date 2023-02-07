#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Feb  1 16:33:16 2023

Helper functions for making analysis plots.

@author: Ray Black
"""
import os
import json
import matplotlib.pyplot as plt


'''
Adds a visual representation of the reward zone to a given ax
c: designates the chosen color
ax: axis to add reward zone to
sim_dict: sim parameter dict including reward zone parameters
'''
def add_reward_zone(ax, sim_dict, c='r'):
        
        reward_zone = plt.Circle((sim_dict['goal']['x_position'], sim_dict['goal']['y_position']),
                                 sim_dict['goal']['reward_recep_field'], color=c, alpha=0.1, fill=True,
                                 label='reward zone')
        ax.add_patch(reward_zone)