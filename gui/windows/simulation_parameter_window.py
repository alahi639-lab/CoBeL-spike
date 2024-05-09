import utils.CobelSpikeOriginalParams as OriginalParameters
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QPixmap
from PyQt5.QtWidgets import (
    QWidget, 
    QVBoxLayout, 
    QLineEdit, 
    QPushButton, 
    QGridLayout, 
    QLabel,
    QSpacerItem,
    QSizePolicy,
    QHBoxLayout,
    QScrollArea
)


class SimulationParameterWidget(QWidget):
    def __init__(self):
        super().__init__()
        self.init_ui()
    
    def init_ui(self):  
        self.original_sim_params = OriginalParameters.getAllSimParameters()    

        main_layout = QHBoxLayout(self) 

        self.goal_layouts = []

        # Create the simulation parameters layout
        self.sim_params_layout = QVBoxLayout()
        self.sim_params_layout.setAlignment(Qt.AlignTop)
        
        # Create the initial trial configuration and add it
        trial_config_layout = self.get_trial_config_layout(hidden_at_start=True)
        self.sim_params_layout = self.add_layout_to_layout(trial_config_layout, self.sim_params_layout)
        
        # Add the add trial button
        add_trial_button_layout = self.get_add_trial_button_layout()
        self.sim_params_layout = self.add_layout_to_layout(add_trial_button_layout, self.sim_params_layout)

        # Create visualization container 
        visualization_layout = self.get_visualization_layout()

        # turn sim_params_layout into a scrollable widget
        sim_params_scroll_layout = self.turn_layout_to_scroll_layout(self.sim_params_layout)

        # Add containers to the main layout
        main_layout = self.add_layout_to_layout(sim_params_scroll_layout, main_layout)
        main_layout = self.add_layout_to_layout(visualization_layout, main_layout) 

        self.setLayout(main_layout) 

    def turn_layout_to_scroll_layout(self, sim_params_layout):
        sim_params_widget = QWidget()
        sim_params_widget.setLayout(sim_params_layout)
        
        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setWidget(sim_params_widget)
        scroll_area.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        # scroll layout
        scroll_layout = QVBoxLayout()
        scroll_layout.addWidget(scroll_area)

        return scroll_layout
    
    def get_visualization_layout(self):
        visualization_layout = QVBoxLayout()
        visualization = self.get_visualization()
        visualization_layout.addWidget(visualization)
        return visualization_layout 

    def get_visualization(self):
        # TODO Add real plot
        img_pixmap = QPixmap('gui/resources/imgs/network_params.png')
        img = QLabel()
        img.setMargin(50)
        img.setPixmap(img_pixmap)
        return img
    
    def get_trial_config_layout(self, hidden_at_start=False):
        # get the original trial parameters
        all_sim_params = self.original_sim_params
        trial_params = all_sim_params.get('trial_params', {})

        # create a grid layout for the general trial parameters
        nr_and_time_grid = QGridLayout()
        nr_and_time_grid.setColumnStretch(0, 1)
        nr_and_time_grid.addWidget(QLabel("Max trial duration: "), 0, 0)
        nr_and_time_grid.addWidget(QLineEdit(str(trial_params.get('max_tr_dur', [0])[0])), 0, 1, alignment=Qt.AlignLeft)
        nr_and_time_grid.addWidget(QLabel("Number of trials: "), 1, 0)
        nr_and_time_grid.addWidget(QLineEdit(str(all_sim_params.get('max_num_trs', 0))), 1, 1, alignment=Qt.AlignLeft)

        # add start position accordion
        start_pos_accordion = self.get_start_pos(trial_params)

        # add goal position accordion
        goal_pos_accordion = self.get_goal_pos(trial_params)
        add_goal_button_layout = self.get_add_goal_button_layout()

        # create a vertical layout for the trial parameters
        trial_config_layout = QVBoxLayout()
        trial_config_layout.addLayout(nr_and_time_grid)
        trial_config_layout = self.add_layout_to_layout(start_pos_accordion, trial_config_layout)
        trial_config_layout = self.add_layout_to_layout(goal_pos_accordion, trial_config_layout)
        trial_config_layout = self.add_layout_to_layout(add_goal_button_layout, trial_config_layout)


        # get the number of widgets in self.sim_params_layout
        nr_of_widgets = self.sim_params_layout.count()

        # add deletebutton if nr_of_widgets + 1 > 1
        add_delete_button = False
        if nr_of_widgets + 1 > 1:
            add_delete_button = True

        trial_config_layout.setObjectName(f"trialConfigLayout{nr_of_widgets + 1}")

        trial_config_accordion = self.create_accordion_layout(f"Trial Config {nr_of_widgets + 1}", trial_config_layout, hidden_at_start, add_delete_button)
        return trial_config_accordion
    
    def get_start_pos(self, trial_params):
        start_pos_layout = QGridLayout()
        start_pos_layout.setColumnStretch(0, 1)
        start_pos_layout.addWidget(QLabel("Start x"), 0, 0)
        start_pos_layout.addWidget(QLineEdit(str(trial_params.get('start_x', [0.0])[0])), 0, 1, alignment=Qt.AlignLeft)
        start_pos_layout.addWidget(QLabel("Start y"), 1, 0)
        start_pos_layout.addWidget(QLineEdit(str(trial_params.get('start_y', [0.0])[0])), 1, 1, alignment=Qt.AlignLeft)
        start_pos_accordion = self.create_accordion_layout("Start Position", start_pos_layout, hidden_at_start=False)
        return start_pos_accordion

    def get_goal_pos(self, trial_params, add_delete_button=False, goal_count=1):
        goal_pos_layout = QGridLayout()
        goal_pos_layout.setColumnStretch(0, 1)
        goal_pos_layout.addWidget(QLabel("Goal Shape"), 0, 0)
        goal_pos_layout.addWidget(QLineEdit(str(trial_params.get('goal_shape', ["round"])[0])), 0, 1, alignment=Qt.AlignLeft)
        goal_pos_layout.addWidget(QLabel("Goal Size"), 1, 0)
        goal_pos_layout.addWidget(QLineEdit(str(trial_params.get('goal_size1', [0.0])[0])), 1, 1, alignment=Qt.AlignLeft)
        goal_pos_layout.addWidget(QLabel("Goal x"), 2, 0)
        goal_pos_layout.addWidget(QLineEdit(str(trial_params.get('goal_x', [0.0])[0])), 2, 1, alignment=Qt.AlignLeft)
        goal_pos_layout.addWidget(QLabel("Goal y"), 3, 0)
        goal_pos_layout.addWidget(QLineEdit(str(trial_params.get('goal_y', [0.0])[0])), 3, 1, alignment=Qt.AlignLeft)
        goal_pos_accordion = self.create_accordion_layout(f"Goal Position {goal_count}", goal_pos_layout, hidden_at_start=False, add_delete_button=add_delete_button, delete_button_name='deleteGoalButton')
        return goal_pos_accordion
            
    def create_accordion_layout(self, acc_title, acc_body_layout, hidden_at_start=True, add_delete_button=False, delete_button_name='deleteTrialButton'):
        # Turn acc_body_layout into a widget
        acc_body_widget = QWidget()
        acc_body_widget.setLayout(acc_body_layout)
        acc_body_widget.setContentsMargins(50, 0, 0, 0)
        acc_body_widget.setHidden(hidden_at_start)

        # Open/close button
        acc_button = QPushButton(acc_title, objectName='accordionHeaderButton')
        acc_button.clicked.connect(lambda: self.on_accordion_clicked(acc_body_widget, acc_button))
        self.on_accordion_clicked(acc_body_widget, acc_button)

        # Button layout: Horizontal layout to contain both the accordion and delete buttons
        button_layout = QHBoxLayout()
        button_layout.addWidget(acc_button)
        button_layout.addSpacerItem(QSpacerItem(40, 20, QSizePolicy.Expanding, QSizePolicy.Minimum))

        # Delete button
        if add_delete_button:
            delete_button = QPushButton("-")
            delete_button.clicked.connect(self.on_delete_trial_clicked)
            delete_button.setObjectName(delete_button_name)
            delete_button.setFixedWidth(40) 
            delete_button.setFixedHeight(40)
            button_layout.addWidget(delete_button)

        # Accordion layout: Vertical layout to contain the button layout and the accordion body widget
        accordion_layout = QVBoxLayout()
        accordion_layout.setAlignment(Qt.AlignLeft)
        accordion_layout.addLayout(button_layout)
        accordion_layout.addWidget(acc_body_widget)

        return accordion_layout
    
    def on_accordion_clicked(self, acc_body, acc_button):
        # Toggle visibility of the accordion body
        acc_body.setHidden(not acc_body.isHidden())

        # Update the button text based on whether the accordion is open or closed
        if acc_body.isHidden():
            acc_button.setText("▶ " + acc_button.text().strip("▶ ▼"))
        else:
            acc_button.setText("▼ " + acc_button.text().strip("▶ ▼"))

    def get_add_trial_button_layout(self):
        # create button itself
        add_button = QPushButton("+")
        add_button.clicked.connect(self.on_add_trial_clicked)

        # create layout for the button
        add_button_layout = QVBoxLayout()
        add_button_layout.setAlignment(Qt.AlignTop)
        add_button_layout.addWidget(add_button)
        return add_button_layout
    
    def get_add_goal_button_layout(self):
        # create button itself
        add_button = QPushButton("+")
        add_button.clicked.connect(self.on_add_goal_clicked)

        # create layout for the button
        add_button_layout = QVBoxLayout()
        add_button_layout.setAlignment(Qt.AlignTop)
        add_button_layout.addWidget(add_button)
        add_button_layout.setObjectName('addGoalButtonLayout')
        return add_button_layout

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

    def on_add_trial_clicked(self):
        add_trial_button_layout = self.sender().parentWidget().layout()
        self.sim_params_layout.removeWidget(add_trial_button_layout.parentWidget())
        trail_config_layout = self.get_trial_config_layout()
        self.sim_params_layout = self.add_layout_to_layout(trail_config_layout, self.sim_params_layout)
        add_trial_button_layout = self.get_add_trial_button_layout()
        self.sim_params_layout = self.add_layout_to_layout(add_trial_button_layout, self.sim_params_layout)

    def get_detele_trail_button_layout(self):
        # create button itself
        delete_button = QPushButton("-")
        delete_button.clicked.connect(self.on_delete_trial_clicked)
        delete_button.setObjectName('deleteTrialButton')

        # create layout for the button
        delete_trial_button_layout = QVBoxLayout()
        delete_trial_button_layout.setAlignment(Qt.AlignTop)
        delete_trial_button_layout.addWidget(delete_button)
        delete_trial_button_layout.setObjectName('deleteTrialButtonLayout')
        return delete_trial_button_layout
    
    def on_delete_trial_clicked(self):
        button_widget = self.sender()
        name_of_the_button = button_widget.objectName()
        immediate_parent_widget = button_widget.parentWidget()
        parent_of_immediate = immediate_parent_widget.parentWidget()
        parent_layout = parent_of_immediate.layout()
        self.sim_params_layout.removeWidget(immediate_parent_widget.layout().parentWidget())
        if name_of_the_button == 'deleteGoalButton':
            add_goal_button_layout = self.get_add_goal_button_layout()
            parent_layout = self.add_layout_to_layout(add_goal_button_layout, parent_layout)

    def add_layout_to_layout(self, layout_1, layout_2):
        """Converts layout_1 to a widget and adds it to layout_2."""
        layout_1_widget = QWidget()
        layout_1_widget.setLayout(layout_1)
        layout_2.addWidget(layout_1_widget)
        return layout_2
    
    def remove_layout_from_layout(self, layout_1, layout_2):
        """Converts layout_1 to a widget and adds it to layout_2."""
        layout_1_widget = QWidget()
        layout_1_widget.setLayout(layout_1)
        layout_2.removeWidget(layout_1_widget)
        return layout_2
    
def create_simulation_parameter_widget():
    """ Factory function to create and return a ConfigWidget instance. """
    return SimulationParameterWidget()