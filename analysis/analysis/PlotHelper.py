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

def read_sim_data(data_path='../openfield', sim_file='sim_params.json'):
        """
        (copied from PositionFile.py)
        loads the simulation parameters from the json file

        Parameters
        ----------
        data_path : TYPE, optional
            DESCRIPTION. The default is '../openfield'.
        sim_file : TYPE, optional
            DESCRIPTION. The default is 'sim_params.json'.

        Returns
        -------
        Dictionary which contains simulation parameters. This might need to change if more functions are added.

        """
        sim_file_path = os.path.join(data_path, sim_file)
        sim_dict = {}
        with open(sim_file_path, "r") as f:
            sim_dict = json.load(f)
        return sim_dict

'''
TODO: How should the parameters for this be chosen? It seems a bit strange to fetch the values out of the sim_param file each time

Adds a visual representation of the reward zone to a given ax
c: designates the chosen color
ax: axis to add reward zone to
'''
def add_reward_zone(ax, c='r'):
        sim_dict = read_sim_data()
        
        reward_zone = plt.Circle((sim_dict['goal']['x_position'], sim_dict['goal']['y_position']),
                                 sim_dict['goal']['reward_recep_field'], color=c, alpha=0.1, fill=True,
                                 label='reward zone')
        ax.add_patch(reward_zone)