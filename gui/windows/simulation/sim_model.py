import utils.CobelSpikeOriginalParams as OriginalParameters


class SimulationParams:
    def __init__(self):
        # Initialize the simulation parameters from an external source or with defaults
        self.original_parameters = OriginalParameters.getAllSimParameters()
        self.original_trial_params = self.original_parameters.get('trial_params', [])
        self.ui_model = {'trial_params': []}
        self.add_trial()

    def add_trial(self):
        # Logic to add a new trial with default or empty parameters
        trial_params = self.create_default_trial_params()
        self.ui_model['trial_params'].append(trial_params)
        # set all other trials to closed
        for i, trial in enumerate(self.ui_model['trial_params']):
            if i != len(self.ui_model['trial_params']) -1:
                trial["acc_closed"] = True

    def delete_trial(self, trial_id):
        # Remove a trial by index or ID
        if trial_id < len(self.ui_model.get('trial_params', [])):
            del self.ui_model['trial_params'][trial_id]

    def add_goal(self, trial_id):
        # Add a goal to a specific trial
        if trial_id < len(self.ui_model.get('trial_params', [])):
            self.ui_model['trial_params'][trial_id]['Goal Positions'].append(self.create_default_goal_params())

    def delete_goal(self, trial_id, goal_id):
        # Remove a goal from a specific trial
        if trial_id < len(self.ui_model.get('trial_params', [])):
            if goal_id < len(self.ui_model['trial_params'][trial_id].get('Goal Positions', [])):
                del self.ui_model['trial_params'][trial_id]['Goal Positions'][goal_id]
    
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
        # Returns a default set of trial parameters
        default_start_params = {
            "Start x": self.original_trial_params.get('start_x', [0.0])[0],
            "Start y": self.original_trial_params.get('start_y', [0.0])[0],
            "acc_closed": False,
        }
        return default_start_params

    def create_default_goal_params(self):
        # Returns a default set of goal parameters
        default_goal_params = {
            "Goal Shape": self.original_trial_params.get('goal_shape', ["round"])[0],
            "Goal Size 1": self.original_trial_params.get('goal_size1', [0.0])[0],
            "Goal Size 2": self.original_trial_params.get('goal_size2', [0.0])[0],
            "Goal x": self.original_trial_params.get('goal_x', [0.0])[0],
            "Goal y": self.original_trial_params.get('goal_y', [0.0])[0],
            "acc_closed": False,
        }

        return default_goal_params
    
    def update_trial_accordion(self, trial_index):
        self.ui_model['trial_params'][trial_index]["acc_closed"] = not self.ui_model['trial_params'][trial_index]["acc_closed"]
        # if that trial is open, close all other trials
        if self.ui_model['trial_params'][trial_index]["acc_closed"] == False:
            for i, trial in enumerate(self.ui_model['trial_params']):
                if i != trial_index:
                    trial["acc_closed"] = True

    def update_goal_accordion(self, trial_index):
        # Update the view when a goal accordion is clicked
        self.ui_model['trial_params'][trial_index]['Goal Positions']["acc_closed"] = not self.ui_model['trial_params'][trial_index]['Goal Positions']["acc_closed"]

    def update_start_position_accordion(self, trial_index):
        # Update the view when a start position accordion is clicked
        self.ui_model['trial_params'][trial_index]['Start Position']["acc_closed"] = not self.ui_model['trial_params'][trial_index]['Start Position']["acc_closed"]

    def update_start_position(self, trial_index, param_name, value):
        # Update the specific start position parameter
        if trial_index < len(self.ui_model['trial_params']):
            try:
                self.ui_model['trial_params'][trial_index]['Start Position'][param_name] = float(value)
            except ValueError:
                self.ui_model['trial_params'][trial_index]['Start Position'][param_name] = value

    def update_goal_position(self, trial_index, param_name, value):
        # Update the specific goal position parameter
        if trial_index < len(self.ui_model['trial_params']):
            try:
                self.ui_model['trial_params'][trial_index]['Goal Positions'][param_name] = float(value)
            except ValueError:
                self.ui_model['trial_params'][trial_index]['Goal Positions'][param_name] = value

