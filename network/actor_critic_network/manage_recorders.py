#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import pandas as pd
import os
import glob
import re

def merge_recorder_files(data_path, first_merge=False, return_layer2_ids = False):
    
    """
    Cleans and merges all recorder files generated during the simulation into master files.
    Assumes recorder files are named in the format: '<type>-<unique_id>-0.gdf'
    and master files are named as '<type>-0.gdf'.
    """
    # Define the types of recorders to merge
    recorder_types = ["place", "action", "layer2", "layer2_inh", "border","dopamine_l2", "dopamine_l2_action","action_multimeter"]
    weights_recorded = ["l2-l2", "layer2","l2-l2inh"]

    # Merge recorder files
    for recorder_type in recorder_types:
        # Find all files matching the recorder type
        recorder_files = glob.glob(os.path.join(data_path, f"{recorder_type}-*-0.gdf"))
        recorder_files.sort()  # Ensure consistent order for determining the "first" file
        
        if recorder_type == "layer2":  
            data = pd.read_csv(recorder_files[0], sep='\t', header=2)
            layer2_neurons_fired_id = data["sender"].unique() 

        # Define the master file name
        master_file = os.path.join(data_path, f"{recorder_type}-0.gdf")
        
        # Preprocess and merge new files
        with open(master_file, 'a') as master:
            for i, file in enumerate(recorder_files):
                with open(file, 'r') as f:
                    lines = f.readlines()
                
                if first_merge:
                    # Preserve all lines in the first merge
                    cleaned_lines = lines
                else:
                    # Skip the first 3 lines in subsequent merges (header and comments)
                    cleaned_lines = lines[3:]
                
                # Write cleaned lines to the master file
                master.writelines(cleaned_lines)
                
                # Optionally delete the individual recorder file after merging
                os.remove(file)
        
        #print(f"Merged {len(recorder_files)} cleaned files into {master_file}.")
    
    # Merge weight files
    for weight_recorders in weights_recorded:
        weight_files = glob.glob(os.path.join(data_path, f"{weight_recorders}-*-0.csv"))
   
        master_file = os.path.join(data_path, f"{weight_recorders}-0.csv")
        
        # Preprocess and merge new files
        with open(master_file, 'a') as master:
            for i, file in enumerate(weight_files):
                with open(file, 'r') as f:
                    lines = f.readlines()
                
                if first_merge:
                    # Preserve all lines in the first merge
                    cleaned_lines = lines
                else:
                    # Skip the first 3 lines in subsequent merges (header and comments)
                    cleaned_lines = lines[3:]
                
                # Write cleaned lines to the master file
                master.writelines(cleaned_lines)
                
                # Optionally delete the individual weight file after merging
                os.remove(file)
        
       # print(f"Merged {len(weight_files)} cleaned files into {master_file}.")

    if return_layer2_ids:
        return layer2_neurons_fired_id 
    

def match_filenames(data_path):
    
    # List all files in the specified directory
    files = os.listdir(data_path)
    
    # Define a regular expression pattern to match the filenames with global ID
    # It will capture the base name (before the global ID), preserve the '-0' and the file extension
    pattern = re.compile(r'^(.*)-\d+-0(\..*)$')
    
    # Loop through the files in the directory
    for file in files:
        # Match files that have a global ID in their name (e.g., 'layer2-2492-0.dat')
        match = pattern.match(file)
        if match:
            # Get the base filename (without the global ID part) and the file extension
            base_filename = match.group(1)  # This will be 'layer2' for 'layer2-2492-0.dat'
            extension = match.group(2)      # This will be the file extension, e.g., '.dat'
    
            # Create the new filename by removing the global ID part and keeping '-0' and the extension
            new_filename = base_filename + '-0' + extension  # e.g., 'layer2-0.dat'
    
            # Construct full paths for old and new filenames
            old_filepath = os.path.join(data_path, file)
            new_filepath = os.path.join(data_path, new_filename)
    
            # Check if the new filename already exists and delete it if necessary
            if os.path.exists(new_filepath):
                os.remove(new_filepath)
                print(f"Deleted existing file: {new_filepath}")
    
            # Rename the file if the new filename is different
            if old_filepath != new_filepath:
                os.rename(old_filepath, new_filepath)
                print(f"Renamed {old_filepath} to {new_filepath}")
    print("Renaming complete.")