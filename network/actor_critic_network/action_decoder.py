#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import numpy as np
import os

class ActionDecoder:
    def __init__(self, data_path, min_id, decay_rate, speed, num_neurons=40):
        self.data_path = data_path
        self.speed = speed
        self.decay_rate = decay_rate
        self.num_neurons = num_neurons
        self.action_fr = np.zeros(self.num_neurons)  # Firing rates initialized to zero
        self.action_dir = np.zeros((self.num_neurons, 2))  # Directions initialized to zero
        self.current_line = 0

    def load_action_dir(self):

        with open(os.path.join(self.data_path, "actionID_dir.dat"), 'r') as f:
            next(f)
            first_line = f.readline().strip()  # Read the first data line
            
            if not first_line:  # Check if file contains only header
                raise ValueError("File contains only header or is empty.")

            first_parts = first_line.split()
            first_n_id = int(first_parts[0])  # Get first neuron ID
            self.min_id = first_n_id  # Store minimum ID

            x = float(first_parts[1])
            y = float(first_parts[2])
            self.action_dir[0] = [x, y]
            print('min_id_action',self.min_id)

            for line in f:
                # Split the line into parts (assuming IDs are in the first column, and x and y are in subsequent columns)
                parts = line.split()
                n_id = int(parts[0]) - first_n_id
                
                x = float(parts[1])
                y = float(parts[2])
                
                # Ensure the neuron ID is within bounds
                if 0 <= n_id < self.num_neurons:
                    # Update the action_dir with the new x, y coordinates for this neuron ID
                    self.action_dir[n_id] = [x, y]
            print('action_dir',self.action_dir)

    def calculate_action(self,start_time):

        action_file = os.path.join(self.data_path, "action-0.gdf")
        f = open(action_file, 'r')

        # Apply exponential decay to firing rates (assuming action_fr is globally defined)
        
        self.action_fr *= self.decay_rate
        #print('action_fr_beore',action_fr)
        # Read the rest of the file from the current position (not re-reading old lines)
        for line in f:
            self.current_line += 1  # Increment the line counter for each new line read

            # Skip lines that are comments, metadata, or irrelevant
            if line.startswith("#") or line.startswith("sender") or line.strip() == "":
                continue

            # Process the line safely
            parts = line.split()
            if len(parts) < 2:
                # If the line doesn't have enough parts, skip it
                print(f"Skipping malformed line at position {self.current_line}: {line.strip()}")
                continue

            try:
                # Parse neuron ID and spike time
                neuron_id = int(parts[0]) - self.min_id # Adjust neuron ID
                spike_time = float(parts[1])
            except ValueError as e:
                # Handle parsing errors gracefully
                print(f"Skipping invalid line at position {self.current_line}: {line.strip()} (Error: {e})")
                continue

            # Process the spike if it's within the desired time range
            if spike_time >= start_time:
                if 0 <= neuron_id < self.num_neurons:
                    self.action_fr[neuron_id] += self.speed # Update firing rate

        # Calculate the action vector
        action_vec_x = np.dot(np.array(self.action_dir[:,0]) , np.array(self.action_fr))
        action_vec_y = np.dot(np.array(self.action_dir[:,1]) , np.array(self.action_fr))
        #print('action_fr_after',action_fr)
        #print('action_dir[:,0]',action_dir[:,0])
        #print('action_fr',action_fr)
        action_vec = [action_vec_x, action_vec_y]
        #print('action_vec',action_vec)
        return action_vec