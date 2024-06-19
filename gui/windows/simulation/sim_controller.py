from windows.simulation.sim_view import SimulationParameterWidget
import utils.CobelSpikeOriginalParams as OriginalParameters
import pandas as pd
import json


class SimulationController:
    def __init__(self, view):
        self.view: SimulationParameterWidget = view
        self.original_sim_parameters = OriginalParameters.getAllSimParameters()
        self.original_env_parameters = OriginalParameters.getAllEnvParameters()
        self.original_trial_params = self.original_sim_parameters.get('trial_params', [])
        self.reset_ui_model()
        self.view.set_controller(self)
        self.add_trial()

    def reset_ui_model(self):
        openfield_size = self.original_env_parameters.get('environment', {}).get('openfield', {})
        self.ui_model = {'trial_params': [],
                         'openfield_size': openfield_size}
        
    def reset_sim_parameters(self):
        self.reset_ui_model()
        self.add_trial()
        
    def add_trial(self):
        trial_params = self.create_default_trial_params()
        self.ui_model['trial_params'].append(trial_params)

        # set all other trials to closed
        for i, trial in enumerate(self.ui_model['trial_params']):
            if i != len(self.ui_model['trial_params']) -1:
                trial["acc_closed"] = True

        self.view.update_simulation_parameters()
        self.view.update_plot() 

    def create_default_trial_params(self):
        # Returns a default set of trial parameters
        default_trial_params = {
            "Max trial duration": self.original_trial_params.get('max_tr_dur', [0])[0],
            "Number of trials": self.original_trial_params.get('num_trials', [1])[0],
            "Start Position": self.create_default_start_params(),
            "Goal Positions": self.create_default_goal_params(),
            "acc_closed": False,
        }
        return default_trial_params
    
    def create_default_start_params(self):
        default_start_params = {
            "Start x": self.original_trial_params.get('start_x', [0.0])[0],
            "Start y": self.original_trial_params.get('start_y', [0.0])[0],
            "acc_closed": False,
        }
        return default_start_params

    def create_default_goal_params(self):
        default_goal_params = {
            "Goal Shape": self.original_trial_params.get('goal_shape', ["round"])[0],
            "Goal Size 1": self.original_trial_params.get('goal_size1', [0.0])[0],
            "Goal Size 2": self.original_trial_params.get('goal_size2', [0.0])[0],
            "Goal x": self.original_trial_params.get('goal_x', [0.0])[0],
            "Goal y": self.original_trial_params.get('goal_y', [0.0])[0],
            "acc_closed": False,
        }

        return default_goal_params

    def delete_trial(self, trial_id):
        # Logic to remove a trial from the model
        if trial_id < len(self.ui_model.get('trial_params', [])):
            del self.ui_model['trial_params'][trial_id]
        self.view.update_simulation_parameters() 
        self.view.update_plot() 

    def add_goal(self, trial_id):
        if trial_id < len(self.ui_model.get('trial_params', [])):
            self.ui_model['trial_params'][trial_id]['Goal Positions'].append(self.create_default_goal_params())
        self.view.update_simulation_parameters()  # Update the view
        self.view.update_plot()

    def load_initial_data(self):
        self.view.update_simulation_parameters() 

    def get_ui_model(self):
        return self.ui_model
    
    def on_accordion_clicked(self, acc_button):
        button_text = acc_button.text()
        # if button_text contains "Trial Config" extract the trial index
        if "Trial Config" in button_text:
            button_index = int(button_text.split()[-1])
            trial_index = button_index - 1
            self.ui_model['trial_params'][trial_index]["acc_closed"] = not self.ui_model['trial_params'][trial_index]["acc_closed"]
            # if that trial is open, close all other trials
            if self.ui_model['trial_params'][trial_index]["acc_closed"] == False:
                for i, trial in enumerate(self.ui_model['trial_params']):
                    if i != trial_index:
                        trial["acc_closed"] = True
        elif "Goal Position" in button_text:
            # find the parent widget of the button
            button_widget = self.view.sender()
            button_parent_widget = button_widget.parentWidget()
            trail_config_widget = button_parent_widget.parentWidget()
            trail_config_layout = trail_config_widget.layout()
            name_of_trial_config_layout = trail_config_layout.objectName()
            trial_index = int(name_of_trial_config_layout.split('_')[-1])
            self.ui_model['trial_params'][trial_index]['Goal Positions']["acc_closed"] = not self.ui_model['trial_params'][trial_index]['Goal Positions']["acc_closed"]
        elif "Start Position" in button_text:
            button_widget = self.view.sender()
            button_parent_widget = button_widget.parentWidget()
            trail_config_widget = button_parent_widget.parentWidget()
            trail_config_layout = trail_config_widget.layout()
            name_of_trial_config_layout = trail_config_layout.objectName()
            trial_index = int(name_of_trial_config_layout.split('_')[-1])
            self.ui_model['trial_params'][trial_index]['Start Position']["acc_closed"] = not self.ui_model['trial_params'][trial_index]['Start Position']["acc_closed"]
        self.view.update_simulation_parameters()
        self.view.update_plot()

    def on_delete_button_clicked(self):
        button_widget = self.view.sender()
        name_of_the_button = button_widget.objectName()
        button_index = int(name_of_the_button.split('_')[-1])

        if 'deleteTrialButton' in name_of_the_button:
            self.delete_trial(button_index)

    def on_add_trial_clicked(self):
        self.add_trial()
    
    def update_start_position(self, trial_index, param_name, value):
        if trial_index < len(self.ui_model['trial_params']):
            try:
                self.ui_model['trial_params'][trial_index]['Start Position'][param_name] = float(value)
            except ValueError:
                self.ui_model['trial_params'][trial_index]['Start Position'][param_name] = value
        self.view.update_plot()  

    def update_goal_position(self, trial_index, param_name, value):
        if trial_index < len(self.ui_model['trial_params']):
            try:
                self.ui_model['trial_params'][trial_index]['Goal Positions'][param_name] = float(value)
            except ValueError:
                self.ui_model['trial_params'][trial_index]['Goal Positions'][param_name] = value
        self.view.update_plot() 

    def update_trial_param(self, trial_index, param_name, value):
        if trial_index < len(self.ui_model['trial_params']):
            try:
                self.ui_model['trial_params'][trial_index][param_name] = float(value)
            except ValueError:
                self.ui_model['trial_params'][trial_index][param_name] = value
        self.view.update_cumulated_trial_params(ui_model=self.ui_model)

    def update_env_params(self, changed_property, new_property_value):
        self.ui_model['openfield_size'][changed_property] = new_property_value
        self.view.update_plot()  

    def generate_sim_param_files(self, save_files):
        # Initialize the new trial_params dictionary
        new_trial_params = {
            "goal_shape": [],
            "goal_size1": [],
            "goal_size2": [],
            "goal_x": [],
            "goal_y": [],
            "start_x": [],
            "start_y": [],
            "max_tr_dur": [],
        }

        # Loop through each trial in the ui_model and add its parameters to new_trial_params
        for trial in self.ui_model['trial_params']:
            new_trial_params["goal_shape"].append(trial["Goal Positions"]["Goal Shape"])
            new_trial_params["goal_size1"].append(trial["Goal Positions"]["Goal Size 1"])
            new_trial_params["goal_size2"].append(trial["Goal Positions"]["Goal Size 2"])
            new_trial_params["goal_x"].append(trial["Goal Positions"]["Goal x"])
            new_trial_params["goal_y"].append(trial["Goal Positions"]["Goal y"])
            new_trial_params["start_x"].append(trial["Start Position"]["Start x"])
            new_trial_params["start_y"].append(trial["Start Position"]["Start y"])
            new_trial_params["max_tr_dur"].append(trial["Max trial duration"])

        # Set the trial_params in the original_parameters to the new values
        self.original_sim_parameters['trial_params'] = new_trial_params

        # Sum the number of trials across all trials and set it in the original_parameters
        total_number_of_trials = sum(trial["Number of trials"] for trial in self.ui_model['trial_params'])
        self.original_sim_parameters['max_num_trs'] = int(total_number_of_trials)

        # Call function to generate .dat file
        dat_trials = self.generate_files(self.original_sim_parameters, save_files)
        return dat_trials
    

    def generate_files(self, sim_parameters, save_files):
        total_trial_num = sim_parameters['max_num_trs']
        trial_param_dict = sim_parameters['trial_params']

        tmp = {
            'trial_num': range(1, total_trial_num + 1)
        }

        for key, param in trial_param_dict.items():
            n = len(param)
            if n > total_trial_num:
                print(f'Too many parameters given! {n} trial parameters found for {total_trial_num} trials.')
                n = total_trial_num
            
            q = total_trial_num // n
            r = total_trial_num % n
            indexer = [x for x in range(n) for i in range(q)]
            tmp[key] = [param[i] for i in indexer]

            if r > 0:
                print(f'Trial parameters are not evenly distributed among trials! {q} parameter sets were given for {total_trial_num} trials.')
                tmp[key] += [param[-1] for i in range(r)]
        
        total_simtime = sum(tmp['max_tr_dur'], 1000)
        sim_parameters['simtime'] = total_simtime

        # Create DataFrame of trials
        trials = pd.DataFrame(tmp)
        
        if save_files:
            # Write sim params to json file in openfield
            with open('./sim_params.json', 'w+') as fl:
                json.dump(sim_parameters, fl, indent=2)

            # Write DataFrame to CSV file
            trials.to_csv('trials_params.dat', sep="\t", index=False)
            
        return trials, sim_parameters