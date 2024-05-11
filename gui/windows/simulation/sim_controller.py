from windows.simulation.sim_model import SimulationParams
from windows.simulation.sim_view import SimulationParameterWidget

class SimulationController:
    def __init__(self, model, view):
        self.model: SimulationParams = model
        self.view: SimulationParameterWidget = view
        self.view.set_controller(self)

    def add_trial(self):
        # Logic to add a new trial to the model
        new_trial_params = self.model.add_trial()  # Assuming the model has an 'add_trial' method
        self.view.update_simulation_parameters()  # Trigger the view to reflect the model changes

    def delete_trial(self, trial_id):
        # Logic to remove a trial from the model
        self.model.delete_trial(trial_id)  # Assuming the model has a 'delete_trial' method
        self.view.update_simulation_parameters()  # Update view to reflect changes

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
    def on_accordion_clicked(self, acc_body, acc_button):
        # Toggle visibility of the accordion body
        acc_body.setHidden(not acc_body.isHidden())

        # Update the button text based on whether the accordion is open or closed
        if acc_body.isHidden():
            acc_button.setText("▶ " + acc_button.text().strip("▶ ▼"))
        else:
            acc_button.setText("▼ " + acc_button.text().strip("▶ ▼"))

    # def on_delete_trial_clicked(self):
    #     button_widget = self.sender()
    #     name_of_the_button = button_widget.objectName()
    #     immediate_parent_widget = button_widget.parentWidget()
    #     parent_of_immediate = immediate_parent_widget.parentWidget()
    #     parent_layout = parent_of_immediate.layout()
    #     self.sim_params_layout.removeWidget(immediate_parent_widget.layout().parentWidget())
    #     if name_of_the_button == 'deleteGoalButton':
    #         add_goal_button_layout = self.get_add_goal_button_layout()
    #         parent_layout = self.add_layout_to_layout(add_goal_button_layout, parent_layout)

    # def on_add_trial_clicked(self):
    #     add_trial_button_layout = self.sender().parentWidget().layout()
    #     self.sim_params_layout.removeWidget(add_trial_button_layout.parentWidget())
    #     trail_config_layout = self.get_trial_config_layout()
    #     self.sim_params_layout = self.add_layout_to_layout(trail_config_layout, self.sim_params_layout)
    #     add_trial_button_layout = self.get_add_trial_button_layout()
    #     self.sim_params_layout = self.add_layout_to_layout(add_trial_button_layout, self.sim_params_layout)

    def on_add_goal_clicked(self):
        all_sim_params = self.original_sim_params
        trial_params = all_sim_params.get('trial_params', {})

        # The widget containing the button that triggered this event
        button_widget = self.sender()
        immediate_parent_widget = button_widget.parentWidget()

        # Assuming that the immediate parent widget is itself inside another widget that has the layout we need to modify
        parent_of_immediate = immediate_parent_widget.parentWidget()
        parent_layout = parent_of_immediate.layout()

        # get length of the parent layout
        nr_of_widgets = parent_layout.count()

        # add goal position accordion
        goal_pos_accordion = self.get_goal_pos(trial_params, add_delete_button=True, goal_count=nr_of_widgets - 2)
        add_goal_button_layout = self.get_add_goal_button_layout()
        # remove the add goal button layout
        parent_layout.removeWidget(immediate_parent_widget)
        parent_layout = self.add_layout_to_layout(goal_pos_accordion, parent_layout)
        if nr_of_widgets - 2 < 2:
            parent_layout = self.add_layout_to_layout(add_goal_button_layout, parent_layout)


