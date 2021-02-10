#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Feb  3 15:42:06 2021

@author: amit
"""




import unittest
import numpy as np
import pandas as pd
import json

import os

param1 = 1
param2 = 1
class TestCoBeLSpike(unittest.TestCase):
    def _compare_data(self, data_paths):        
        NUM_ITER = 10000
        ref_path = data_paths[0]
        new_data_path = data_paths[1]
        ref_data = pd.read_csv(ref_path)
        new_data = pd.read_csv(new_data_path)
        ref_dur = ref_data.duration.to_numpy()
        new_dur = new_data.duration.to_numpy()
        diff = ref_dur.mean() - new_dur.mean()
        pooled_dur = np.concatenate((ref_dur, new_dur))
        diff_shuffle = np.zeros(NUM_ITER)
        for i in range(NUM_ITER):
            np.random.shuffle(pooled_dur)
            diff_shuffle[i] = \
                pooled_dur[:ref_dur.size].mean() - \
                pooled_dur[ref_dur.size:].mean()
            p_val = np.min((np.sum(diff_shuffle>diff)/NUM_ITER,
                       np.sum(diff_shuffle<diff)/NUM_ITER))
        if p_val < 0.05:
            print("fail")
            return False
        else:
            print("success")
            return True
    def test_duration(self):
        flag = False
        os.chdir('openfield')
        call_result = os.system('./run_sim_openfield_recursive.sh {} {}' .format(param1, param2))
        os.chdir('..')
        REF_DATA_PATH = "unit_tests/reference_datafiles/behavior_data_GT.txt"
        #IT MUST READ FROM SIM_PARAMS.JSON FOR THE FOLLOWING DATA.
        computed_file = "data/nestsim/20-12-14-W60-placetest-rep7/data-tr1/behvavior_data.txt"  # data from this file must be used
        flag = self._compare_data([REF_DATA_PATH, computed_file])
        #--------------------------------

        self.assertEqual(flag,True) 
        
            
if __name__ == '__main__':
    
    unittest.main()
