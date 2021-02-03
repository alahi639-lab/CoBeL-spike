#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Feb  3 15:42:06 2021

@author: amit
"""


import sys
sys.path.append("./")

import unittest
import numpy as np

import subprocess
import shlex

param1 = 1
param2 = 2
class TestCoBeLSpike(unittest.TestCase):    
    def test_duration(self):
        flag = False
        subprocess.call(shlex.split('./openfield/run_sim_openfield_recursive.sh ', param1,' ', param2))
        
        # The testing process is done here and flag is assigned to True if the test is a success.
        
        computed_file = "data/nestsim/20-12-14-W60-placetest-rep7/data-tr1/behvavior_data.txt"  # data from this file must be used
        test_file = "<test file name>" # this file must be used to check the ground truth.




        #--------------------------------

        self.assertEqual(flag,True) 
        
            
if __name__ == '__main__':
    
    unittest.main()
