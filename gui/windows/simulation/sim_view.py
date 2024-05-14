from PyQt5.QtCore import Qt
from PyQt5.QtGui import QPixmap
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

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
import matplotlib.pyplot as plt

# to get rid of circular imports and still be able to jump to the definition of SimulationController
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from windows.simulation.sim_controller import SimulationController

class SimulationParameterWidget(QWidget):
    def __init__(self):
        super().__init__()
        self.controller: SimulationController = None

    def set_controller(self, controller):
        self.controller = controller
        self.init_ui()  # Reinitialize UI to reflect updated controller

    def init_ui(self):
        # Basic layout
        self.layout = QHBoxLayout(self)
        self.setLayout(self.layout)

        # Add the parameter and visualization sections
        self.add_simulation_parameters_section()
        self.add_visualization_section()
    
    def add_visualization_section(self):
        # Initialize the plot widget once
        self.plot_widget = PlotCanvas(self, width=10, height=4, dpi=60)
        self.layout.addWidget(self.plot_widget)

        # Initial plot update
        self.update_plot()

    def add_simulation_parameters_section(self):
        # Scroll area for parameters
        self.scroll_area = QScrollArea()
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        # Create a new sim_params_widget
        self.sim_params_widget = None

        # Initial trial configuration (modularized to allow dynamic updates)
        self.update_simulation_parameters()

        # Add to main layout
        self.layout.addWidget(self.scroll_area)

    def update_simulation_parameters(self):
        # Remove the old sim_params_widget and its layout if it exists
        if self.sim_params_widget:
            self.sim_params_widget.deleteLater()  # Ensure the old widget is marked for deletion

        # Create a new sim_params_widget
        self.sim_params_widget = QWidget()
        self.sim_params_layout = QVBoxLayout(self.sim_params_widget)
        self.sim_params_layout.setAlignment(Qt.AlignTop)

        # Populate the new sim_params_layout
        ui_model = self.controller.get_ui_model()  # Controller fetches model data
        for index, trial_params in enumerate(ui_model["trial_params"]):
            self.sim_params_layout.addLayout(self.create_trial_config_layout(trial_params, index))

        # Add the add trial button
        add_trial_button_layout = self.get_add_trial_button_layout()
        self.sim_params_layout.addLayout(add_trial_button_layout)

        # Set the new widget in the scroll area again
        self.scroll_area.setWidget(self.sim_params_widget)
    
    def update_plot(self):
        ui_model = self.controller.get_ui_model()
        if self.plot_widget:
            self.plot_widget.plot(ui_model)


    def create_trial_config_layout(self, trial_params, index):
        # create a vertical layout for the trial parameters
        trial_config_layout = QVBoxLayout()

        # add general trial parameters
        nr_and_time_grid = QGridLayout()
        nr_and_time_grid.setColumnStretch(0, 1)
        for i, key in enumerate(trial_params.keys()):
            if key == 'Start Position' or key == 'Goal Positions' or key == 'acc_closed':
                continue
            nr_and_time_grid.addWidget(QLabel(f"{key}: "), i, 0)
            nr_and_time_grid.addWidget(QLineEdit(str(trial_params[key])), i, 1, alignment=Qt.AlignLeft)
        trial_config_layout.addLayout(nr_and_time_grid)


        # add start position accordion
        start_pos_accordion = self.get_start_pos(trial_params["Start Position"])
        trial_config_layout = self.add_layout_to_layout(start_pos_accordion, trial_config_layout)


        # add goal position accordion
        number_of_goals = len(trial_params["Goal Positions"])
        for i, goal_position in enumerate(trial_params["Goal Positions"]):
            add_delete_button = False
            if i > 0:
                add_delete_button = True
            goal_pos_accordion = self.get_goal_pos(goal_position, add_delete_button=add_delete_button, goal_count=i+1)
            trial_config_layout = self.add_layout_to_layout(goal_pos_accordion, trial_config_layout)
            if i+1 == number_of_goals and i+1 != 2:
                add_goal_button_layout = self.get_add_goal_button_layout()
                trial_config_layout = self.add_layout_to_layout(add_goal_button_layout, trial_config_layout)


        # add deletebutton if nr_of_widgets + 1 > 1
        add_delete_button = False
        if index + 1 > 1:
            add_delete_button = True

        trial_config_layout.setObjectName(f"trialConfigLayout_{str(index)}")
        acc_closed = trial_params.get('acc_closed', False)
        trial_config_accordion = self.create_accordion_layout(
            f"Trial Config {index + 1}", 
            trial_config_layout, 
            acc_closed, 
            add_delete_button,
            delete_button_name=f'deleteTrialButton_{index}'
            )
        return trial_config_accordion
    
    def get_start_pos(self, start_params):
        start_pos_layout = QGridLayout()
        start_pos_layout.setColumnStretch(0, 1)
        acc_closed = start_params.get('acc_closed', False)
        for i, key in enumerate(start_params.keys()):
            if key == "acc_closed":
                continue
            start_pos_layout.addWidget(QLabel(f"{key}: "), i, 0)
            start_pos_layout.addWidget(QLineEdit(str(start_params[key])), i, 1, alignment=Qt.AlignLeft)
        start_pos_accordion = self.create_accordion_layout(
            "Start Position", 
            start_pos_layout, 
            acc_closed=acc_closed
            )
        return start_pos_accordion

    def get_goal_pos(self, goal_position, add_delete_button, goal_count):
        goal_pos_layout = QGridLayout()
        goal_pos_layout.setColumnStretch(0, 1)
        acc_closed = goal_position.get('acc_closed', False)
        for j, key in enumerate(goal_position.keys()):
            if key == "acc_closed":
                continue
            goal_pos_layout.addWidget(QLabel(f"{key}: "), j, 0)
            goal_pos_layout.addWidget(QLineEdit(str(goal_position[key])), j, 1, alignment=Qt.AlignLeft)
        goal_pos_accordion = self.create_accordion_layout(
            f"Goal Position {goal_count}", 
            goal_pos_layout, 
            acc_closed=acc_closed, 
            add_delete_button=add_delete_button, 
            delete_button_name=f'deleteGoalButton_{goal_count-1}'
            )
        return goal_pos_accordion
    
    def create_accordion_layout(self, acc_title, acc_body_layout, acc_closed, add_delete_button=False, delete_button_name=''):
        # Turn acc_body_layout into a widget
        acc_body_widget = QWidget()
        acc_body_widget.setLayout(acc_body_layout)
        acc_body_widget.setContentsMargins(50, 0, 0, 0)
        acc_body_widget.setHidden(acc_closed)

        # Open/close button
        if acc_closed:
            acc_button = QPushButton("▶ " + acc_title, objectName='accordionHeaderButton')
        else:
            acc_button = QPushButton("▼ " + acc_title, objectName='accordionHeaderButton')

        acc_button.clicked.connect(lambda: self.controller.on_accordion_clicked(acc_button))
        # self.controller.on_accordion_clicked(acc_body_widget, acc_button)

        # Button layout: Horizontal layout to contain both the accordion and delete buttons
        button_layout = QHBoxLayout()
        button_layout.addWidget(acc_button)
        button_layout.addSpacerItem(QSpacerItem(40, 20, QSizePolicy.Expanding, QSizePolicy.Minimum))

        # Delete button
        if add_delete_button:
            delete_button = QPushButton("-")
            delete_button.clicked.connect(self.controller.on_delete_button_clicked)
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

    def get_add_trial_button_layout(self):
        # create button itself
        add_button = QPushButton("+")
        add_button.clicked.connect(self.controller.on_add_trial_clicked)

        # create layout for the button
        add_button_layout = QVBoxLayout()
        add_button_layout.setAlignment(Qt.AlignTop)
        add_button_layout.addWidget(add_button)
        return add_button_layout
    
    def get_add_goal_button_layout(self):
        # create button itself
        add_button = QPushButton("+")
        add_button.clicked.connect(self.controller.on_add_goal_clicked)

        # create layout for the button
        add_button_layout = QVBoxLayout()
        add_button_layout.setAlignment(Qt.AlignTop)
        add_button_layout.addWidget(add_button)
        add_button_layout.setObjectName('addGoalButtonLayout')
        return add_button_layout
    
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
    
    def add_layout_to_layout(self, layout_1, layout_2):
        """Converts layout_1 to a widget and adds it to layout_2."""
        layout_1_widget = QWidget()
        layout_1_widget.setLayout(layout_1)
        layout_2.addWidget(layout_1_widget, alignment=Qt.AlignTop)
        return layout_2

class PlotCanvas(FigureCanvas):
    def __init__(self, parent=None, width=5, height=4, dpi=100):
        self.fig = Figure(figsize=(width, height), dpi=dpi)
        self.axes = self.fig.add_subplot(111)
        super().__init__(self.fig)
        self.setParent(parent)

    def plot(self, ui_model):
        # Clear the previous plot
        self.axes.clear()

        # Set plot boundaries
        self.axes.set_xlim(-1, 1)
        self.axes.set_ylim(-1, 1)

        # Extract the specific trial configuration where acc_closed == False
        trial_config = next((trial for trial in ui_model["trial_params"] if not trial["acc_closed"]), None)
        
        if trial_config:
            # Plot start position
            start_pos = trial_config["Start Position"]
            if not start_pos["acc_closed"]:
                self.axes.plot(start_pos["Start x"], start_pos["Start y"], 'bo', label='Start')

            # Track if 'Goal' label has been added to avoid duplicates
            goal_label_added = False

            # Plot goal positions
            for goal in trial_config["Goal Positions"]:
                if not goal["acc_closed"]:
                    if goal["Goal Shape"] == "round":
                        circle = plt.Circle((goal["Goal x"], goal["Goal y"]), goal["Goal Size"], color='r', fill=False, label='Goal' if not goal_label_added else "")
                        self.axes.add_patch(circle)
                    elif goal["Goal Shape"] == "square":
                        square = plt.Rectangle((goal["Goal x"] - goal["Goal Size"]/2, goal["Goal y"] - goal["Goal Size"]/2), goal["Goal Size"], goal["Goal Size"], color='r', fill=False, label='Goal' if not goal_label_added else "")
                        self.axes.add_patch(square)
                    goal_label_added = True

        # Add labels and legend
        self.axes.set_xlabel("X")
        self.axes.set_ylabel("Y")
        self.axes.set_title("Start and Goal Positions")
        self.axes.legend()

        # Draw the canvas
        self.draw()
