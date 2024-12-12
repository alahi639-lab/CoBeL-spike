import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import json

# Define base paths

format_ = 'svg'

base_paths1 = ["/local/behnam/gpu01/final_paper"]
base_paths2 = ["/local/behnam/gpu02/final_paper"]
base_paths3 = ["/local/behnam/gpu03/final_paper"]


base_paths = base_paths1+base_paths2+base_paths3
def get_noise_fr(new_root):
    # The path to your JSON file in the new_root directory
    file_path =new_root +'/network_params_spikingnet.json'
    
    # Open the JSON file for reading
    with open(file_path, 'r') as file:
        # Parse the JSON file
        data = json.load(file)
    
        # Print the data
    # Check if 'noise' is a key in the dictionary
    if 'noise' in data.keys():
        fr_noise = int(data['noise']['cells_prop']['max_fr'])
    else:
        fr_noise = 0
    return fr_noise


def read_raw_data(base_paths):
    error_list = []
    
    # Initialize lists to store data
    merged_data_list = []  # Updated list name
    vector_data = []  # Initialize list for the additional file
    
    # Define the files to search for in each subfolder
    files_to_search = ["complete_beh_data.dat", "DTW_optimal_path.dat"]
    
    # Additional check for "_f" in the path and len(beh_df) == 60
    for base_path in base_paths:
        if "_f" not in base_path:
            for root, dirs, files in os.walk(base_path):
                if all(file_to_search in files for file_to_search in files_to_search):
                    # Load data into DataFrames
                    beh_df = pd.read_csv(os.path.join(root, "complete_beh_data.dat"), delimiter='\t')
                    dtw_data = pd.read_csv(os.path.join(root, "DTW_optimal_path.dat"), delimiter='\t')
    
                    # Drop columns with Unnamed
                    beh_df = beh_df.loc[:, ~beh_df.columns.str.contains('^Unnamed')]
                    if ("trial" in beh_df.columns) and (len(beh_df) == len(dtw_data)):
                        new_root = root.replace("fig-", "agent")
                        fr_noise = get_noise_fr(new_root)
                        file_path = os.path.join(new_root, "trials_params.dat")
                        trials_params = pd.read_csv(file_path,sep="\t")
                        different_indices = trials_params.index[trials_params['goal_x'] != trials_params['goal_x'].shift(1)].tolist()
                        different_indices = [index + 1 for index in different_indices]  
                        beh_df["trial_switch"] = str(different_indices)
                        beh_df["with_trial_switch"] = len(str(different_indices))
                       
                        # Check if len(beh_df) == 60
        
    #                    # Merge beh_df and select columns from dtw_data
    #                    merged_data = pd.merge(beh_df, dtw_data[['trial', 'DTW']], on='trial')
                        beh_df['DTW'] = dtw_data['DTW'].values
                        beh_df['fr_noise'] = fr_noise
    #                    # Append merged_data to the merged_data_list
                        merged_data_list.append(beh_df)
        
                        
                    else:
                          #print("still beh_df needs to be updated: \t"  +root )#
                          error_list.append(root)
    
                        
    
    # Concatenate all DataFrames in the merged_data_list
    beh_dataframe = pd.concat(merged_data_list, ignore_index=True)
    
    beh_dataframe["tr_duration"] = beh_dataframe["tr_duration"]/1000
    # Concatenate all DataFrames in the vector_data list
#    vector_dataframe = pd.concat(vector_data, ignore_index=True)

    
    return beh_dataframe


def save_dataframes(beh_dataframe):
    filname = "summary_beh_dataframe_final.csv"
    beh_dataframe.to_csv(filname, sep="\t", index=False)
    print("saved in '{}'".format(filname))
    beh_dataframe = beh_dataframe.loc[beh_dataframe['fr_noise']==2000]
    filname = "summary_beh_dataframe_final_2000.csv"
    beh_dataframe.to_csv(filname, sep="\t", index=False)    
    print("saved in '{}'".format(filname))





beh_dataframe = read_raw_data(base_paths)
save_dataframes(beh_dataframe)
def read_dataframes():
    file_list = ["summary_beh_dataframe_final.csv"]
    
    beh_dataframe = pd.read_csv(file_list[0], sep="\t")
    return beh_dataframe


#beh_dataframe =  read_dataframes()
