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
    QStyle,
    QHBoxLayout,
    QScrollArea
)


class SimulationParameterWidget(QWidget):
    def __init__(self):
        super().__init__()
        self.init_ui()
    
    def init_ui(self):        
        # initialize default simulation parameters
        self.original_sim_params = OriginalParameters.getAllSimParameters()
        self.trial_configs = []

        main_layout = QHBoxLayout(self) # Main layout for the page

        # Create simulation parameter container
        self.sim_params_container = QVBoxLayout()
        self.sim_params_container.setAlignment(Qt.AlignTop)

        # Scroll area for simulation parameters
        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)  
        scroll_area_widget_contents = QWidget()
        scroll_area_widget_contents.setLayout(self.sim_params_container)
        scroll_area.setWidget(scroll_area_widget_contents)

        # Create the initial trial configuration and add it
        trial_config_initial = self.create_trial_config_accordion(open_status=True)
        self.add_trial_config(trial_config_initial)
        self.add_add_button()  # Add the add button to the simulation parameter container

        # Create visualization container 
        # TODO Add real plot
        visualization_container = QVBoxLayout()
        img_pixmap = QPixmap('gui/resources/imgs/network_params.png')
        img = QLabel()
        img.setMargin(50)
        img.setPixmap(img_pixmap)
        visualization_container.addWidget(img)  # Add the visualization to the visualization container

        # Add containers to the main layout
        main_layout.addWidget(scroll_area)  # Add scroll area (containing sim_params) to main layout
        visualization_container_widget = QWidget()  # This widget holds the visualization layout
        visualization_container_widget.setLayout(visualization_container)
        main_layout.addWidget(visualization_container_widget)  # Add visualization to the right side

        self.setLayout(main_layout) 
    

    def create_trial_config_accordion(self, open_status=False):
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

        # create a vertical layout for the trial parameters
        trial_hidden_containers = QVBoxLayout()
        trial_hidden_containers.addLayout(nr_and_time_grid)
        trial_hidden_containers.addWidget(start_pos_accordion)
        trial_hidden_containers.addWidget(goal_pos_accordion)
        
        # create the trial configuration widget as an accordion container
        trial_widget = QWidget()
        trial_widget.setLayout(trial_hidden_containers)
        self.trial_configs.append(trial_widget)
        trial_config_nr = len(self.trial_configs)
        trial_config_container = self.create_accordion_widget(f"Trial Config {trial_config_nr}", trial_widget, open_status)
        return trial_config_container
    
    def get_start_pos(self, trial_params):
        start_pos_grid = QGridLayout()
        start_pos_grid.setColumnStretch(0, 1)
        start_pos_grid.addWidget(QLabel("Start x"), 0, 0)
        start_pos_grid.addWidget(QLineEdit(str(trial_params.get('start_x', [0.0])[0])), 0, 1, alignment=Qt.AlignLeft)
        start_pos_grid.addWidget(QLabel("Start y"), 1, 0)
        start_pos_grid.addWidget(QLineEdit(str(trial_params.get('start_y', [0.0])[0])), 1, 1, alignment=Qt.AlignLeft)
        start_pos_widget = QWidget()
        start_pos_widget.setLayout(start_pos_grid)
        start_pos_container = self.create_accordion_widget("Start Position", start_pos_widget)
        start_pos_accordion = QWidget()
        start_pos_accordion.setLayout(start_pos_container)
        return start_pos_accordion

    def get_goal_pos(self, trial_params):
        goal_pos_grid = QGridLayout()
        goal_pos_grid.setColumnStretch(0, 1)
        goal_pos_grid.addWidget(QLabel("Goal Shape"), 0, 0)
        goal_pos_grid.addWidget(QLineEdit(str(trial_params.get('goal_shape', ["round"])[0])), 0, 1, alignment=Qt.AlignLeft)
        goal_pos_grid.addWidget(QLabel("Goal Size"), 1, 0)
        goal_pos_grid.addWidget(QLineEdit(str(trial_params.get('goal_size1', [0.0])[0])), 1, 1, alignment=Qt.AlignLeft)
        goal_pos_grid.addWidget(QLabel("Goal x"), 2, 0)
        goal_pos_grid.addWidget(QLineEdit(str(trial_params.get('goal_x', [0.0])[0])), 2, 1, alignment=Qt.AlignLeft)
        goal_pos_grid.addWidget(QLabel("Goal y"), 3, 0)
        goal_pos_grid.addWidget(QLineEdit(str(trial_params.get('goal_y', [0.0])[0])), 3, 1, alignment=Qt.AlignLeft)
        goal_pos_widget = QWidget()
        goal_pos_widget.setLayout(goal_pos_grid)
        goal_pos_container = self.create_accordion_widget("Goal Position", goal_pos_widget)
        goal_pos_accordion = QWidget()
        goal_pos_accordion.setLayout(goal_pos_container)
        return goal_pos_accordion
            
    def create_accordion_widget(self, acc_title, acc_body_widget, hidden_at_start = False):
        vContainer = QVBoxLayout()
        vContainer.setAlignment(Qt.AlignLeft)
        acc_button = QPushButton(acc_title, objectName='accordionHeaderButton')

        acc_body_widget.setContentsMargins(50,0,0,0) 
        acc_body_widget.setHidden(hidden_at_start)

        acc_button.clicked.connect(lambda: self.on_accordion_clicked(acc_body_widget, acc_button))
        self.on_accordion_clicked(acc_body_widget, acc_button)
        vContainer.addWidget(acc_button)
        vContainer.addWidget(acc_body_widget)

        return vContainer
    
    def on_accordion_clicked(self,acc_body, acc_button):
        acc_body.setHidden(not acc_body.isHidden())

        pixmapiOpen = getattr(QStyle, "SP_TitleBarUnshadeButton")
        iconOpen = self.style().standardIcon(pixmapiOpen)
        pixmapiClosed = getattr(QStyle, "SP_MediaPlay")
        iconClosed = self.style().standardIcon(pixmapiClosed)

        if acc_body.isHidden():
            acc_button.setIcon(iconClosed)
        else:
            acc_button.setIcon(iconOpen)
        

    def add_add_button(self):
        self.add_button = QPushButton("+")
        self.add_button.clicked.connect(self.on_add_clicked)
        self.sim_params_container.addWidget(self.add_button)

    def remove_add_button(self):
        self.sim_params_container.removeWidget(self.add_button)
        self.add_button.deleteLater()

    def add_trial_config(self, trial_config_container):
        trial_config = QWidget()
        trial_config.setLayout(trial_config_container)
        self.sim_params_container.addWidget(trial_config)
    
    def on_add_clicked(self):
        self.remove_add_button()
        new_trial_config = self.create_trial_config_accordion()
        self.add_trial_config(new_trial_config)
        self.add_add_button()

def create_simulation_parameter_widget():
    """ Factory function to create and return a ConfigWidget instance. """
    return SimulationParameterWidget()
