#!/usr/bin/env python
"""Runner for the model created in network.py.

The parameter files required for the model are "sim_params.json" and 
"network_params.json"
"""
from datetime import datetime
import json
import math
import nest
import numpy as np
import pandas as pd
from network_separated_nest3 import Network
#from mpi4py import MPI  # needs to be imported after NEST
import os
import csv
import re
import glob
#comm = MPI.COMM_WORLD

with open('network_params_spikingnet_separated.json', 'r') as fl:
    net_dict = json.load(fl)

with open('sim_params_separated.json', 'r') as fl:
    sim_dict = json.load(fl)
    
with open('env_params.json', 'r') as fl:
    env_dict = json.load(fl)

#with open('trials_params.dat', 'r') as fl:
  #  trials_data = pd.read_csv(fl, sep='\t')

data_path = sim_dict['data_path']
f_tr_loc = open(os.path.join(data_path, 'locs_time.dat'), 'w')
f_tr_loc.write('trial\ttime\tx\ty\n')




net = Network(sim_dict=sim_dict, net_dict=net_dict, env_dict=env_dict)
net.setup()

#comm.Barrier()
start = datetime.now()

# Total simulation time
total_simtime = sim_dict['simtime']
explore_duration = sim_dict['explore']['max_tr_dur']
rest_duration= sim_dict['rest']['max_tr_dur']

chunk_size = 1.0    
num_chunks = int(np.ceil(explore_duration / chunk_size))

# Global variables
NUM_NEURONS = 40
tau = 10.0  # Example time constant (similar to `tau` in C++)
timestep = 1.0  # Time step for decay calculation
decay_rate = math.exp(-chunk_size / tau)  # Decay rate for exponential decay
action_fr = np.zeros(NUM_NEURONS)  # Firing rates initialized to zero
action_dir = np.zeros((NUM_NEURONS, 2))  # Directions initialized to zero
current_line = 0  # Start reading from the beginning of the file initially
current_x = 0.0
current_y=0.0
current_t=0.0

# Define global variables for each column
trial_type = []  # Store the 'type' column
goal_shape = []  # Store the 'goal_shape' column
goal_size1 = []  # Store the 'goal_size1' column
goal_size2 = []  # Store the 'goal_size2' column
goal_x = []      # Store the 'goal_x' column
goal_y = []      # Store the 'goal_y' column
start_x = []     # Store the 'start_x' column
start_y = []     # Store the 'start_y' column
max_tr_dur = []  # Store the 'max_tr_dur' column

action_file = None  # File handle
f = None


x_max = env_dict["environment"]["openfield"]["xmax_position"]
x_min =env_dict["environment"]["openfield"]["xmin_position"]
y_max =env_dict["environment"]["openfield"]["ymax_position"]
y_min =env_dict["environment"]["openfield"]["ymin_position"]

print("start the netwrok_runner after creating the network")




def load_trial_data():
    """Reads trial data from a .dat file and populates global arrays indexed by trial number."""
    global trial_type, goal_shape, goal_size1, goal_size2, goal_x, goal_y, start_x, start_y, max_tr_dur
    
    file_path="trials_params.dat"
    with open(file_path, "r") as f:
        reader = csv.DictReader(f, delimiter="\t")
        
        for row in reader:
            # Append each column's value to its respective list
            trial_type.append(row["type"])
            goal_shape.append(row["goal_shape"])
            goal_size1.append(float(row["goal_size1"]))
            goal_size2.append(float(row["goal_size2"]))
            goal_x.append(float(row["goal_x"]))
            goal_y.append(float(row["goal_y"]))
            start_x.append(float(row["start_x"]))
            start_y.append(float(row["start_y"]))
            max_tr_dur.append(float(row["max_tr_dur"]))

    
def load_action_dir():
    global action_dir

    with open(os.path.join(data_path, "actionID_dir.dat"), 'r') as f:
        next(f)
        first_line = f.readline()
        first_parts = first_line.split()
        first_n_id = int(first_parts[0]) 

        for line in f:
            # Split the line into parts (assuming IDs are in the first column, and x and y are in subsequent columns)
            parts = line.split()
            n_id = int(parts[0]) - first_n_id
            
            x = float(parts[1])
            y = float(parts[2])
            
            # Ensure the neuron ID is within bounds
            if 0 <= n_id < NUM_NEURONS:
                # Update the action_dir with the new x, y coordinates for this neuron ID
                action_dir[n_id] = [x, y]

def initialize_action_file():
    global action_file, f, current_line
    # Use glob to find the action file with the random number in its name
    '''
    action_files = glob.glob(os.path.join(data_path, "action*0.gdf"))

    # Check if any action file is found
    if not action_files:
        print("No action file found!")
        return False  # Return False if no file is found

    # Open the first action file found
    action_file = action_files[0]
    '''
    action_file = os.path.join(data_path, "action-0.gdf")
    f = open(action_file, 'r')

    # Skip metadata and comment lines at the beginning
    # Read lines until we reach the data lines (skip header lines such as "sender time_ms")
    while True:
        line = next(f)
        if line.startswith("sender"):
            break  # Stop when we reach the data part

    return True  # Return True if file is opened successfully

# Function to read spikes from `action-0.gdf` and calculate firing rates
def calculate_action(start_time):
    global action_fr, current_line

    action_file = os.path.join(data_path, "action-0.gdf")
    f = open(action_file, 'r')

    # Apply exponential decay to firing rates (assuming action_fr is globally defined)
    action_fr *= decay_rate

    # Read the rest of the file from the current position (not re-reading old lines)
    for line in f:
        current_line += 1  # Increment the line counter for each new line read

        # Skip lines that are comments, metadata, or irrelevant
        if line.startswith("#") or line.startswith("sender") or line.strip() == "":
            continue

        # Process the line safely
        parts = line.split()
        if len(parts) < 2:
            # If the line doesn't have enough parts, skip it
            print(f"Skipping malformed line at position {current_line}: {line.strip()}")
            continue

        try:
            # Parse neuron ID and spike time
            neuron_id = int(parts[0]) - 442  # Adjust neuron ID
            spike_time = float(parts[1])
        except ValueError as e:
            # Handle parsing errors gracefully
            print(f"Skipping invalid line at position {current_line}: {line.strip()} (Error: {e})")
            continue

        # Process the spike if it's within the desired time range
        if spike_time >= start_time:
            if 0 <= neuron_id < NUM_NEURONS:
                action_fr[neuron_id] += 0.005  # Update firing rate

    # Calculate the action vector
    action_vec = np.sum(action_dir * action_fr[:, None], axis=0)

    return action_vec

'''
def merge_recorder_files(first_merge=False):
    """
    Cleans and merges all recorder files generated during the simulation into master files.
    Assumes recorder files are named in the format: '<type>-<unique_id>-0.gdf'
    and master files are named as '<type>-0.gdf'.
    """
    # Define the types of recorders to merge
    recorder_types = ["place", "action", "layer2", "layer2_inh","border"]
    weights_recorded = ["l2-l2", "layer2"]
    for recorder_type in recorder_types:
        # Find all files matching the recorder type
        recorder_files = glob.glob(os.path.join(data_path, f"{recorder_type}-*-0.gdf"))
        

        # Define the master file name
        master_file = os.path.join(data_path, f"{recorder_type}-0.gdf")
        
        # Preprocess new files to remove non-integer-starting lines
        for file in recorder_files:
            with open(file, 'r') as f:
                lines = f.readlines()
            
            # Filter lines to only include those starting with integers
            if not first_merge:
                lines = [line for line in lines if line.strip() and line[0].isdigit()]
            

            # Overwrite the file with cleaned content
            with open(file, 'w') as f:
                f.writelines(lines)
        
        # Merge cleaned files into the master file
        with open(master_file, 'a') as master:
            for file in recorder_files:
                with open(file, 'r') as f:
                    master.writelines(f.readlines())
                
                # Optionally delete the individual recorder file after merging
                os.remove(file)
        
        print(f"Merged {len(recorder_files)} cleaned files into {master_file}.")


    for weight_recorders in weights_recorded:

        weight_files= glob.glob(os.path.join(data_path, f"{weight_recorders}-*-0.csv"))

        master_file = os.path.join(data_path, f"{weight_recorders}-0.csv")

        for file in weight_files:
            with open(file, 'r') as f:
                lines = f.readlines()
            
            # Filter lines to only include those starting with integers
            if not first_merge:
                lines = [line for line in lines if line.strip() and line[0].isdigit()]
            

            # Overwrite the file with cleaned content
            with open(file, 'w') as f:
                f.writelines(lines)
        
        # Merge cleaned files into the master file
        with open(master_file, 'a') as master:
            for file in weight_files:
                with open(file, 'r') as f:
                    master.writelines(f.readlines())
                
                # Optionally delete the individual recorder file after merging
                os.remove(file)
        
        print(f"Merged {len(weight_files)} cleaned files into {master_file}.")
'''


def merge_recorder_files(first_merge=False):
    """
    Cleans and merges all recorder files generated during the simulation into master files.
    Assumes recorder files are named in the format: '<type>-<unique_id>-0.gdf'
    and master files are named as '<type>-0.gdf'.
    """
    # Define the types of recorders to merge
    recorder_types = ["place", "action", "layer2", "layer2_inh", "border","dopamine_l2", "dopamine_l2_action","action_multimeter"]
    weights_recorded = ["l2-l2", "layer2"]

    # Merge recorder files
    for recorder_type in recorder_types:
        # Find all files matching the recorder type
        recorder_files = glob.glob(os.path.join(data_path, f"{recorder_type}-*-0.gdf"))
        recorder_files.sort()  # Ensure consistent order for determining the "first" file
        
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

def store_weights(current_time):
    # Define populations and weights
    pre_pop = ['layer2', 'layer2']
    post_pop = ['layer2', 'action']
    weights_recorded = ["l2-l2", "l2-action"]

    # Iterate over recorded weights
    for i, weight_record in enumerate(weights_recorded):
        
        master_file = os.path.join(data_path, f"{weight_record}.gdf")
        
        with open(master_file, 'a') as master:
            # Fetch connections
            conns = net.get_weights(pre_pop[i], post_pop[i])
            
            # Write connection details to file
            for row in conns:
                stat_tmp = nest.GetStatus(row)[0]
                master.write('{}\t{}\t{}\t{}\n'.format(
                    current_time, stat_tmp['source'], stat_tmp['target'], stat_tmp['weight']
                ))


print("start the netwrok_runner after creating the network")

def simulate_trials():
    # Initialize the simulation
    global current_x, current_y,current_t,f_tr_loc,action_fr
    start = datetime.now()
    for trial_num in range(len(trial_type)):  # Loop through all trials
        #if current_t == 0 :
         #  store_weights(0.0)
        trial_duration = max_tr_dur[trial_num]
        trial_type_current = trial_type[trial_num]
        end_time_trial = current_t + trial_duration
        current_x = start_x[trial_num]
        current_y = start_y[trial_num]
        goal_position = np.array([goal_x[trial_num], goal_y[trial_num]])  
        goal_radius = goal_size1[trial_num]
        print(f"Starting Trial {trial_num + 1} ({trial_type_current})...")
        action_fr = np.zeros(NUM_NEURONS)
        if trial_type_current == "explore":
            # Divide the trial duration into chunks

              # Example chunk size in ms (adjust as needed)
            num_chunks = int((trial_duration + chunk_size - 1) // chunk_size)  # Ceiling division
            reached_goal=False
            for step in range(num_chunks):
                # Determine start and end time for this chunk
                if not reached_goal:
                    start_time = current_t
                    #start_time = step * chunk_size
                    #end_time = min((step + 1) * chunk_size, trial_duration)
                    end_time = start_time + min(chunk_size, trial_duration - (step * chunk_size))
                    duration = end_time - start_time

                    # Call calculate_step (if it modifies the environment, rates, etc.)
                    if step > 0:
                        start_integration_time = (step - 1) * chunk_size
                        end_integration_time = start_time
                        action_vec = calculate_action(start_integration_time)
                    else:
                        action_vec =[0,0]
                    current_x +=action_vec[0]
                    current_y += action_vec[1]

                    # Check if the goal reached or if it is going outside of the Env.
                    reached_goal  = bool(np.linalg.norm(np.array([current_x,current_y])- goal_position) <= goal_radius )

                    if current_x > x_max:
                        current_x = x_max
                    if current_x < x_min:
                        current_x = x_min
                    if current_y < y_min:
                        current_y = y_min
                    if current_y > y_max:
                        current_y = y_max


                    # Update inhomogeneous rates
                    net.set_place_input_at_x(start_time,end_time,current_x,current_y,phase='explore')
                    net.Calc_and_set_Border_rates(start_time,current_x,current_y)
                    
                    f_tr_loc.write('{:d}\t{:.5f}\t{:.5f}\t{:.5f}\n'.format(trial_num + 1, current_t, current_x, current_y))

                    #print(f"Simulating Trial {trial_num + 1} - Chunk {step + 1}/{num_chunks} ({start_time}-{end_time} ms)...")
                    nest.Simulate(duration)
                    
                    current_t += duration
                    if start_time== 0.0:
                        merge_recorder_files(first_merge=True)
                    else:
                        merge_recorder_files(first_merge=False)
                     #   initialize_action_file()
                    
                    if reached_goal:
                        print(f"Reached goal in exploration trial {trial_num+1} at time {current_t} ms.")
                        net.set_dopamine_input_at_x(current_t+1.0,phase='explore')
                        remained_time_in_trial = end_time_trial  - current_t
                        time_points_idol = np.arange(current_t, end_time_trial, chunk_size)
                        for i , t in enumerate(time_points_idol):
                            f_tr_loc.write('{:d}\t{:.5f}\t{:.5f}\t{:.5f}\n'.format(trial_num + 1, t, current_x, current_y))
                            
                        print(f"Simulating Trial after reaching goal {trial_num + 1} ({trial_type_current}, {remained_time_in_trial} ms)...")
                        net.set_place_input_at_x(current_t,end_time_trial,current_x,current_y,phase='rest')

                        nest.Simulate(remained_time_in_trial)
                        merge_recorder_files(first_merge=False)
                        current_t += remained_time_in_trial
                        break  # Exit the loop after completing this chunk
            
            #store_weights(current_t) 


        elif trial_type_current == "rest":
            # Simulate the entire duration of the trial at once
            print(f"Simulating Trial {trial_num + 1} ({trial_type_current}, {trial_duration} ms)...")
            time_points_rest = np.arange(current_t, current_t+trial_duration, chunk_size)
            for i , t in enumerate(time_points_rest):
                f_tr_loc.write('{:d}\t{:.5f}\t{:.5f}\t{:.5f}\n'.format(trial_num + 1, t, current_x, current_y))
            net.set_place_input_at_x(current_t,current_t+trial_duration,current_x,current_y,phase='rest')
            net.set_dopamine_input_at_x(current_t+1.0,phase='rest')
            nest.Simulate(trial_duration)
            
            if current_t== 0.0:
            	merge_recorder_files(first_merge=True)
            else:
            	merge_recorder_files(first_merge=False)

            current_t += trial_duration
           # store_weights(current_t) 
        else:
            print(f"Unknown trial type '{trial_type_current}' for Trial {trial_num + 1}. Skipping.")

    print("Simulation complete.")
    end=datetime.now()
    print(start, end)
    print(f"Total simulation time: {end - start}")
    print(start, end)
    with open(os.path.join(data_dir,"SimulationTime.dat"),'w') as f:
    	f.write(str(end - start))

print("start the netwrok_runner after creating the network")

load_trial_data()

load_action_dir()
start = datetime.now()
print(start)
simulate_trials()




#nest.Simulate(sim_dict['simtime'])


#run_time = dt.seconds + dt.microseconds / 1000000.
#print('\n\nRUN TIME: {} seconds\n\n'.format(run_time))

'''
print("SAVING CONNECTIONS")
try:
    data_dir = sim_dict['data_path']
    conns=nest.GetConnections()
    store_path=os.path.join(data_dir, "storage.dat")
    with open(store_path, "w") as store:
        #for conn in conns:
        #    store.write(*conn, nest.GetStatus(conn, keys="weight"), "\n")
        for conn in zip(conns, nest.GetStatus(conns, keys="weight")):
            store.write(str(conn[0][0])+" "+str(conn[0][1])+" "+str(conn[1])+"\n")


    print("SAVED AT", store_path)
   
except Exception as e:
    print("An error occurred while saving connections:", e)
'''    
    

# Define the directory where the spike data files are stored
data_dir = sim_dict['data_path']


# List all files in the specified directory
files = os.listdir(data_dir)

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
        old_filepath = os.path.join(data_dir, file)
        new_filepath = os.path.join(data_dir, new_filename)

        # Check if the new filename already exists and delete it if necessary
        if os.path.exists(new_filepath):
            os.remove(new_filepath)
            print(f"Deleted existing file: {new_filepath}")

        # Rename the file if the new filename is different
        if old_filepath != new_filepath:
            os.rename(old_filepath, new_filepath)
            print(f"Renamed {old_filepath} to {new_filepath}")
print("Renaming complete.")
   
	        
