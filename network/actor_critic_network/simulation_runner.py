import numpy as np
from datetime import datetime
import pandas as pd
from network import Network
import os
import glob
from manage_recorders import merge_recorder_files
import nest
from action_decoder import ActionDecoder
 
class SimulationRunner:
    def __init__(self, trials_params: pd.DataFrame, 
                 env_dict: dict, net: Network, 
                 action_runner: ActionDecoder, 
                 data_path: str):
        self.trials_params = trials_params
        self.net = net
        self.current_t = 0.0
        self.successful_trials = 0
        self.data_path = data_path
        self.env_dict = env_dict
        self.action_runner = action_runner
        
        self.f_tr_loc = open(os.path.join(data_path, 'locs_time.dat'), 'w')
        self.f_tr_loc.write('trial\ttime\tx\ty\n')
        
        self.x_max = env_dict["environment"]["openfield"]["xmax_position"]
        self.x_min =env_dict["environment"]["openfield"]["xmin_position"]
        self.y_max =env_dict["environment"]["openfield"]["ymax_position"]
        self.y_min =env_dict["environment"]["openfield"]["ymin_position"]
        
    def synaptic_scaling(self):
        # we should have if of active neurons in the last trial
        files = glob.glob(os.path.join(self.data_path, "layer2*-0.gdf"))
        files.sort()
        data = pd.read_csv(files[0], sep='\t', header=2)
        layer2_neurons_fired_id = data["sender"].unique()
        outgoing_synapses_to_be_scaled = ["layer2","layer2_inh","action"]
        self.net.synaptic_scaling(layer2_neurons_fired_id, outgoing_synapses_to_be_scaled)
        
    def run_explore(self, trial_params: dict, chunk_size: int, seed: int = 0):

        trial_duration = trial_params["max_tr_dur"]
        trial_type_current = trial_params["trial_type"]
        end_time_trial = self.current_t + trial_duration
        self.current_x = trial_params["start_x"]
        self.current_y = trial_params["start_y"]
        goal_position = np.array([trial_params["goal_x"], trial_params["goal_y"]])  
        goal_radius = trial_params["goal_size1"]
        start_exp_phase = self.current_t
        try:
            place_obstacle = trial_params["place_obstacle"]
        except:
            place_obstacle = False
        # Initiate action
        self.action_runner.load_action_dir()
        
        # Example chunk size in ms (adjust as needed)
        num_chunks = int((trial_duration + chunk_size - 1) // chunk_size)  # Ceiling division
        reached_goal=False
        
        for step in range(num_chunks):
            # Determine start and end time for this chunk
            if not reached_goal:
                start_time = self.current_t
                #start_time = step * chunk_size
                #end_time = min((step + 1) * chunk_size, trial_duration)
                end_time = start_time + min(chunk_size, trial_duration - (step * chunk_size))
                duration = end_time - start_time


                #print('current_x',current_x)
                #print('self.current_y',self.current_y)

                # Call calculate_step (if it modifies the environment, rates, etc.)
                steps_in_buffer= int((self.net.net_dict["action"]["clear_input_time"]+ chunk_size - 1) // chunk_size)
                if step > steps_in_buffer:
                    start_integration_time = start_exp_phase + (step - 1) * chunk_size
                    end_integration_time = start_time
                    action_vec = self.action_runner.calculate_action(start_integration_time) 
                else:
                    self.net.reset_action_neurons()
                    action_vec =[0,0]
                self.current_x +=action_vec[0]
                self.current_y += action_vec[1]
                #print('action_vec',action_vec)
                # Check if the goal reached or if it is going outside of the Env.
                reached_goal  = bool(np.linalg.norm(
                    np.array([self.current_x,self.current_y])- goal_position) <= goal_radius )

                if self.current_x > self.x_max + 0.005:
                    self.current_x = self.x_max
                if self.current_x < self.x_min - 0.005:
                    self.current_x = self.x_min
                if self.current_y < self.y_min + 0.005:
                    self.current_y = self.y_min
                if self.current_y > self.y_max - 0.005:
                    self.current_y = self.y_max


                # Update inhomogeneous rates
                self.net.set_place_input_at_x(start_time,self.current_x,self.current_y,phase='explore')
                self.net.Calc_and_set_Border_rates(start_time,self.current_x,self.current_y)
                
                if "context" in trial_params:
                    self.net.set_context_rates(trial_params["context"], self.current_t)
                    
                if place_obstacle:
                    # obs_params = self.env_dict["environment"]["obstacles"]
                    # for center, vert, horiz in zip(obs_params["centers"], obs_params["vert_lengths"], obs_params["horiz_lengths"]):
                    #     xmin = center[0]-horiz/2
                    #     xmax = center[0]+horiz/2
                    #     if self.current_x > xmin and self.current_x < xmax:
                    #         self.current_x = xmin
                    self.net.calc_and_set_obs_rates(start_time, self.current_x, self.current_y)
                        
                self.f_tr_loc.write('{:d}\t{:.5f}\t{:.5f}\t{:.5f}\n'.format(
                    trial_params["Index"] + 1, self.current_t, self.current_x, self.current_y
                    ))
                self.f_tr_loc.flush()
                print(f"Simulating Trial {trial_params['Index'] + 1} - Chunk {step + 1}/{num_chunks} ({start_time}-{end_time} ms)...")
                nest.Simulate(duration)
                        
                self.current_t += duration
                if start_time== 0.0:
                    merge_recorder_files(data_path=self.data_path, first_merge=True)
                else:
                    merge_recorder_files(data_path=self.data_path, first_merge=False)
                    #   initialize_action_file()
                        
                if reached_goal:
                    print(f"Reached goal in exploration trial {trial_params['Index']+1} at time {self.current_t} ms.")
                    self.net.set_dopamine_input_at_x(self.current_t+1.0,phase='explore')
                    remained_time_in_trial = end_time_trial  - self.current_t
                    time_points_idol = np.arange(self.current_t, end_time_trial, chunk_size)
                    for i , t in enumerate(time_points_idol):
                        self.f_tr_loc.write('{:d}\t{:.5f}\t{:.5f}\t{:.5f}\n'.format(trial_params['Index'] + 1, t, self.current_x, self.current_y))
                        self.f_tr_loc.flush()        
                    print(f"Simulating Trial after reaching goal {trial_params['Index'] + 1} ({trial_type_current}, {remained_time_in_trial} ms)...")
                    self.net.set_place_input_at_x(self.current_t,self.current_x,self.current_y,phase='rest')
                    self.net.reset_action_neurons()
                    nest.Simulate(remained_time_in_trial)
                    self.successful_trials += 1
                    
                    #print("Normalizing incomminf weights to action")
                    #net.normalize_weights()
                    print(f"Saving weights after reaching goal ...")
                    self.net.save_weights_after_reaching_goal(self.successful_trials, seed)
                    
                    merge_recorder_files(data_path=self.data_path, first_merge=False)
                    self.current_t += remained_time_in_trial
                    break  # Exit the loop after completing this chunk
    
    def run_forced(self, trial_index: int, path_shape: str):
        pass
    
    def run_rest(self, trial_params: dict, chunk_size: int, trial_index: int):
        
        time_points_rest = np.arange(self.current_t, self.current_t+trial_params["max_tr_dur"], chunk_size)
        self.current_x = trial_params["start_x"]
        self.current_y = trial_params["start_y"]
        
        for i , t in enumerate(time_points_rest):
            self.f_tr_loc.write('{:d}\t{:.5f}\t{:.5f}\t{:.5f}\n'.format(trial_index + 1, t, self.current_x, self.current_y))
        
        self.net.set_place_input_at_x(self.current_t,self.current_x,self.current_y,phase='rest')
        self.net.set_dopamine_input_at_x(self.current_t+1.0,phase='rest')
        self.net.reset_action_neurons()
        nest.Simulate(trial_params["max_tr_dur"])
        
        if self.current_t== 0.0:
            merge_recorder_files(data_path=self.data_path, first_merge=True)
        else:
            	merge_recorder_files(data_path=self.data_path, first_merge=False)

        self.current_t += trial_params["max_tr_dur"]
    
    def simulate_trials(self, seed: int = 0):
        
        start = datetime.now()
        chunk_size = 10.0
        session_num = 0
        for trial_params in self.trials_params.itertuples(index=True, name="Pandas"):  # Loop through all trials
            
            trial_index = trial_params[0]
            param_dict = trial_params._asdict()
            trial_type_current = trial_params.trial_type
            trial_duration = trial_params.max_tr_dur
            
            if trial_index > 0:
                self.synaptic_scaling()

            if trial_type_current == "explore":
                self.run_explore(param_dict,chunk_size, seed = seed)
               
                #store_weights(current_t) 
            elif trial_type_current == "Forced":
                if session_num % 2 == 0:
                    # Forced_path_simulate_trials(trial_index ,"curved" )
                    self.run_forced(trial_index ,"curved")
                else:
                    # Forced_path_simulate_trials(trial_index,"straight" )
                    self.run_forced(trial_index, "straight")
            
            elif trial_type_current == "rest":
                # Simulate the entire duration of the trial at once
                session_num +=1
                print(f"Simulating Trial {trial_index + 1} ({trial_type_current}, {trial_duration} ms)...")
                self.run_rest(param_dict, chunk_size, trial_index)                
            else:
                print(f"Unknown trial type '{trial_type_current}' for Trial {trial_index + 1}. Skipping.")

        print("Simulation complete.")
        print(f"Total simulation time: {datetime.now() - start}")