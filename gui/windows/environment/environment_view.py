from PyQt5.QtCore import Qt
from PyQt5.QtGui import QPixmap, QPalette, QColor
from PyQt5.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QLabel,
    QLineEdit,
    QListWidget,
    QMainWindow,
    QSlider,
    QSpinBox,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QGridLayout,
    QPushButton,
    QStyle,
    QScrollArea
)

from windows.simulation.sim_plot import PlotCanvas
import utils.CobelSpikeOriginalParams as OriginalParameters

class EnvironmentParameterWidget(QWidget):
    def __init__(self):
        super().__init__()
        self.init_ui()
    
    def init_ui(self):

        self.layout = QHBoxLayout(self)
        self.setLayout(self.layout)

        self.add_environment_parameters()
        self.add_visualization()

    def add_environment_parameters(self):
        
        self.scroll_area = QScrollArea()
        self.scroll_area.setWidgetResizable(True)
        #self.scroll_area.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        self.update_environment_parameters()
        self.layout.addWidget(self.scroll_area)

    def add_visualization(self):

        self.plot_widget = PlotCanvas(self, width=10,height=10,dpi=60)
        self.layout.addWidget(self.plot_widget)

    def update_environment_parameters(self):

        original_env_params = OriginalParameters.getAllEnvParameters()
        
        self.environment_params_widget = QWidget()
        self.environment_params_layout = QVBoxLayout(self.environment_params_widget)

        for key, value in original_env_params.items():
            if type(value) is dict:

                acc_body_container = QVBoxLayout()
                for k, v in value.items():
                    if type(v) is dict:
                        params_acc_container = self.create_accordion_widget(k, QWidget())
                        acc_body_container.addLayout(params_acc_container)
                    else:
                        param_grid = QGridLayout()
                        param_grid.setColumnStretch(0,1)
                        param_grid.addWidget(QLabel(k + ":  "), 0,0)
                        param_grid.addWidget(QLineEdit(str(v)), 0,1, alignment=Qt.AlignRight)
                        acc_body_container.addLayout(param_grid)

                acc_body_widget = QWidget()
                acc_body_widget.setLayout(acc_body_container)
                params_acc_container = self.create_accordion_widget(key, acc_body_widget)
                self.environment_params_layout.addLayout(params_acc_container)
            else: 
                param_grid = QGridLayout()
                param_grid.setContentsMargins(0,0,10,0)
                param_grid.addWidget(QLabel(key + ":  "), 0,0)
                param_grid.addWidget(QLineEdit(str(value)), 0,1, alignment=Qt.AlignRight)
                self.environment_params_layout.addLayout(param_grid)

        self.environment_params_layout.setAlignment(Qt.AlignTop)

        self.scroll_area.setWidget(self.environment_params_widget)


    def on_accordion_clicked(self,acc_body, acc_button):
        acc_body.setHidden(not acc_body.isHidden())
        button_text = acc_button.text()[2:]

        if acc_body.isHidden():
            acc_button.setText("▶ " + button_text)
        else:
            acc_button.setText("▼ " + button_text)

    #creates a button (accordion header) and links it with given QWidget (accordion body), that gets hidden/shows when accordion header is clicked
    def create_accordion_widget(self, acc_title, acc_body_widget, acc_open = False):
        vContainer = QVBoxLayout()
        vContainer.setAlignment(Qt.AlignLeft)

        if acc_open:
            acc_button = QPushButton("▼ " + acc_title, objectName='accordionHeaderButton')
        else:
            acc_button = QPushButton("▶ " + acc_title, objectName='accordionHeaderButton')
        
        acc_body_widget.setContentsMargins(50,0,0,0)
        acc_body_widget.setHidden(acc_open)

        acc_button.clicked.connect(lambda: self.on_accordion_clicked(acc_body_widget, acc_button))
        self.on_accordion_clicked(acc_body_widget, acc_button)
        vContainer.addWidget(acc_button)
        vContainer.addWidget(acc_body_widget)

        return vContainer
        

def create_environment_parameter_widget():
    """ Factory function to create and return a ConfigWidget instance. """
    return EnvironmentParameterWidget()
