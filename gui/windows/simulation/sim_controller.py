from windows.simulation.sim_model import SimulationParams
from windows.simulation.sim_view import SimulationParameterWidget

class SimulationController:
    def __init__(self, model, view):
        self.model: SimulationParams = model
        self.view: SimulationParameterWidget = view
        self.view.set_controller(self)

    def add_trial(self):
        # Logic to add a new trial to the model
        self.model.add_trial()  # Assuming the model has an 'add_trial' method
        self.view.update_simulation_parameters()  # Trigger the view to reflect the model changes
        self.view.update_plot()  # Replot with the updated model data

    def delete_trial(self, trial_id):
        # Logic to remove a trial from the model
        self.model.delete_trial(trial_id)  # Assuming the model has a 'delete_trial' method
        self.view.update_simulation_parameters()  # Update view to reflect changes
    
    def delete_goal(self, trial_id, goal_id):
        # Logic to remove a goal from a trial
        self.model.delete_goal(trial_id, goal_id)
        self.view.update_simulation_parameters()

    def add_goal(self, trial_id):
        # Add a goal to a specific trial
        self.model.add_goal(trial_id)  # Assuming the model has an 'add_goal' method
        self.view.update_simulation_parameters()  # Update the view

    def update_trial_parameter(self, trial_id, param_name, value):
        # Update a specific parameter of a trial
        self.model.update_trial_parameter(trial_id, param_name, value)
        self.view.update_simulation_parameters()

    def load_initial_data(self):
        # Load initial data into the model from an external source or defaults
        self.view.update_simulation_parameters()  # Initially populate the view with data

    def get_ui_model(self):
        # Fetches trial parameters from the model to display in the view
        return self.model.ui_model
    
    ### methods that need to be moved to the controller:
    def on_accordion_clicked(self, acc_button):
        button_text = acc_button.text()

        # if button_text contains "Trial Config" extract the trial index
        if "Trial Config" in button_text:
            button_index = int(button_text.split()[-1])
            self.model.update_trial_accordion(button_index -1)
        elif "Goal Position" in button_text:
            # find the parent widget of the button
            button_index = int(button_text.split()[-1])
            button_widget = self.view.sender()
            button_parent_widget = button_widget.parentWidget()
            trail_config_widget = button_parent_widget.parentWidget()
            trail_config_layout = trail_config_widget.layout()
            name_of_trial_config_layout = trail_config_layout.objectName()
            trial_index = int(name_of_trial_config_layout.split('_')[-1])
            self.model.update_goal_accordion(trial_index, button_index -1)
        elif "Start Position" in button_text:
            button_widget = self.view.sender()
            button_parent_widget = button_widget.parentWidget()
            trail_config_widget = button_parent_widget.parentWidget()
            trail_config_layout = trail_config_widget.layout()
            name_of_trial_config_layout = trail_config_layout.objectName()
            trial_index = int(name_of_trial_config_layout.split('_')[-1])
            self.model.update_start_position_accordion(trial_index)
        
        self.view.update_simulation_parameters()
        self.view.update_plot()


    def on_delete_button_clicked(self):
        # logic to identify which delete button was clicked
        button_widget = self.view.sender()
        # get button name 
        button_parent_widget = button_widget.parentWidget()
        trail_config_widget = button_parent_widget.parentWidget()
        trail_config_layout = trail_config_widget.layout()

        name_of_the_button = button_widget.objectName()
        button_index = int(name_of_the_button.split('_')[-1])

        if 'deleteTrialButton' in name_of_the_button:
            self.delete_trial(button_index)
        elif 'deleteGoalButton' in name_of_the_button:
            name_of_trial_config_layout = trail_config_layout.objectName()
            trial_index = int(name_of_trial_config_layout.split('_')[-1])
            self.delete_goal(trial_index, button_index)

    def on_add_goal_clicked(self):
        # logic to identify the trial to which the goal is to be added
        button_widget = self.view.sender()
        button_parent_widget = button_widget.parentWidget()
        trail_config_widget = button_parent_widget.parentWidget()
        trail_config_layout = trail_config_widget.layout()
        name_of_trial_config_layout = trail_config_layout.objectName()
        index_of_trial_config = int(name_of_trial_config_layout.split('_')[-1])
        self.add_goal(index_of_trial_config)

    def on_add_trial_clicked(self):
        self.add_trial()
    
    def update_start_position(self, trial_index, param_name, value):
        # Update the start position parameter in the model
        self.model.update_start_position(trial_index, param_name, value)
        self.view.update_plot()  # Replot with the updated model data

    def update_goal_position(self, trial_index, goal_index, param_name, value):
        # Update the goal position parameter in the model
        self.model.update_goal_position(trial_index, goal_index, param_name, value)
        self.view.update_plot()  # Replot with the updated model data


