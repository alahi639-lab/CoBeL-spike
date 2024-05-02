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
    QStyle
)

import utils.CobelSpikeOriginalParams as OriginalParameters

class NetworkParameterWidget(QWidget):
    def __init__(self):
        super().__init__()
        self.init_ui()
    
    def init_ui(self):

        original_network_params = OriginalParameters.getAllNetworkParameters()
        network_container = QVBoxLayout()
        place_hidden_container = QVBoxLayout()


        place_model = original_network_params['place']['model']
        num_neurons = original_network_params['place']['num_neurons']
        p_nrows = original_network_params['place']['cells_prop']['p_nrows']
        p_ncols = original_network_params['place']['cells_prop']['p_ncols']
        p_row_sigma = original_network_params['place']['cells_prop']['p_row_sigma']
        p_col_sigma = original_network_params['place']['cells_prop']['p_col_sigma']
        rep_index = original_network_params['place']['cells_prop']['rep_index']
        max_fr = original_network_params['place']['cells_prop']['max_fr']

        
        cell_properties_grid = QGridLayout()
        cell_properties_grid.addWidget(QLabel("p_nrows"), 0,0)
        cell_properties_grid.addWidget(QLineEdit(str(p_nrows)), 0,1)
        cell_properties_grid.addWidget(QLabel("p_ncols"), 1,0)
        cell_properties_grid.addWidget(QLineEdit(str(p_ncols)), 1,1)
        cell_properties_grid.addWidget(QLabel("p_row_sigma"), 2,0)
        cell_properties_grid.addWidget(QLineEdit(str(p_row_sigma)), 2,1)
        cell_properties_grid.addWidget(QLabel("p_col_sigma"), 3,0)
        cell_properties_grid.addWidget(QLineEdit(str(p_col_sigma)), 3,1)
        cell_properties_grid.addWidget(QLabel("rep_Index"), 4,0)
        cell_properties_grid.addWidget(QLineEdit(str(rep_index)), 4,1)
        cell_properties_grid.addWidget(QLabel("max_fr"), 5,0)
        cell_properties_grid.addWidget(QLineEdit(str(max_fr)), 5,1)

        cell_properties_widget = QWidget()
        cell_properties_widget.setLayout(cell_properties_grid)

        cell_properties_container = self.create_accordion_widget("Cell Properties", cell_properties_widget)
        inputs_container = self.create_accordion_widget("Inputs", QWidget())
        targets_container = self.create_accordion_widget("Targets", QWidget())
        synapsis_container = self.create_accordion_widget("Synapsis", QWidget())
        dopamin_container = self.create_accordion_widget("Dopamin", QWidget())

        
        place_grid = QGridLayout()
        place_grid.addWidget(QLabel("Model"), 0,0)
        model_combo_box = QComboBox()
        model_combo_box.addItem(place_model)
        place_grid.addWidget(model_combo_box, 0,1)
        place_grid.addWidget(QLabel("Nr. of Neurons"), 1,0)
        place_grid.addWidget(QLineEdit(str(num_neurons)), 1,1)
        

        place_hidden_container.addLayout(place_grid)
        place_hidden_container.addLayout(cell_properties_container)
        place_hidden_container.addLayout(inputs_container)
        place_hidden_container.addLayout(targets_container)
        place_hidden_container.addLayout(synapsis_container)
        place_hidden_container.addLayout(dopamin_container)

        place_widget = QWidget()
        place_widget.setLayout(place_hidden_container)

        place_container = self.create_accordion_widget("Place", place_widget, True)

        network_container.addLayout(place_container)
        network_container.addWidget(QLabel("Action"))
        network_container.addWidget(QLabel("Grid"))
        network_container.addWidget(QLabel("Noise"))
        network_container.addWidget(QLabel("Border"))
        self.setLayout(network_container)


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

    def create_accordion_widget(self, acc_title, acc_body_widget, hidden = False):
        vContainer = QVBoxLayout()
        vContainer.setAlignment(Qt.AlignLeft)
        acc_button = QPushButton(acc_title, objectName='accordionHeaderButton')

        acc_body_widget.setContentsMargins(50,0,0,0)
        acc_body_widget.setHidden(hidden)

        acc_button.clicked.connect(lambda: self.on_accordion_clicked(acc_body_widget, acc_button))
        self.on_accordion_clicked(acc_body_widget, acc_button)
        vContainer.addWidget(acc_button)
        vContainer.addWidget(acc_body_widget)

        return vContainer
        

def create_network_parameter_widget():
    """ Factory function to create and return a ConfigWidget instance. """
    return NetworkParameterWidget()
