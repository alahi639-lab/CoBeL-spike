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

        
        network_container = QVBoxLayout()
        
        place_container = self.create_place_accordion()
        action_container = self.create_accordion_widget("Action", QWidget())
        grid_container = self.create_accordion_widget("Grid", QWidget())
        noise_container = self.create_accordion_widget("Noise", QWidget())
        border_container = self.create_accordion_widget("Border", QWidget())

        network_container.addLayout(place_container)
        network_container.addLayout(action_container)
        network_container.addLayout(grid_container)
        network_container.addLayout(noise_container)
        network_container.addLayout(border_container)
        network_container.setAlignment(Qt.AlignTop)

        img_pixmap = QPixmap('gui/resources/imgs/network_params.png')
        img = QLabel()
        img.setMargin(50)
        img.setPixmap(img_pixmap)

        network_tab_container = QHBoxLayout()
        network_tab_container.addLayout(network_container)
        network_tab_container.addWidget(img)


        self.setLayout(network_tab_container)


    def create_place_accordion(self):
        place_hidden_container = QVBoxLayout()

        #get all nessecary params/dicts of params
        original_network_params = OriginalParameters.getAllNetworkParameters()
        place_model = original_network_params['place']['model']
        num_neurons = original_network_params['place']['num_neurons']
        cell_props = original_network_params['place']['cells_prop']
        syn_params = original_network_params['place']['syn_params']

        #create cell properties tab
        cell_properties_grid = QGridLayout()
        cell_properties_grid.setColumnStretch(0,1)
        for i, prop in enumerate(cell_props.keys()):
            cell_properties_grid.addWidget(QLabel(prop + ":  "), i, 0)
            cell_properties_grid.addWidget(QLineEdit(str(cell_props[prop])), i, 1, alignment=Qt.AlignRight)


        cell_properties_widget = QWidget()
        cell_properties_widget.setLayout(cell_properties_grid)
        cell_properties_container = self.create_accordion_widget("Cell Properties", cell_properties_widget)
        #--------

        #create inputs tab
        inputs_container = self.create_accordion_widget("Inputs", QWidget())
        #--------

        #create targets tab
        targets_container = self.create_accordion_widget("Targets", QWidget())
        #--------

        #create synapsis tab
        synapsis_params_grid = QGridLayout()
        synapsis_params_grid.setColumnStretch(0,1)
        synapsis_params_grid.setAlignment(Qt.AlignRight)
        for i, param in enumerate(syn_params.keys()):
            synapsis_params_grid.addWidget(QLabel(param + ":  "), i, 0)
            synapsis_params_grid.addWidget(QLineEdit(str(syn_params[param])), i, 1, alignment=Qt.AlignRight)

        synapsis_params_widget = QWidget()
        synapsis_params_widget.setStyleSheet("")
        synapsis_params_widget.setLayout(synapsis_params_grid)
        synapsis_params_container = self.create_accordion_widget("Synapsis", synapsis_params_widget)
        #--------

        #create dopamin tab
        dopamin_container = self.create_accordion_widget("Dopamin", QWidget())
        #--------
        
        place_grid = QGridLayout()
        place_grid.setColumnStretch(0,1)
        place_grid.addWidget(QLabel("Model:  "), 0,0)
        model_combo_box = QComboBox()
        model_combo_box.addItem(place_model)
        model_combo_box.setEditable(False)
        place_grid.addWidget(model_combo_box, 0,1)
        place_grid.addWidget(QLabel("Nr. of Neurons:  "), 1,0)
        place_grid.addWidget(QLineEdit(str(num_neurons)), 1,1, alignment=Qt.AlignRight)
        place_grid.setContentsMargins(0,0,10,0)

        #create accordion-body for place tab
        place_hidden_container.addLayout(place_grid)
        place_hidden_container.addLayout(cell_properties_container)
        place_hidden_container.addLayout(inputs_container)
        place_hidden_container.addLayout(targets_container)
        place_hidden_container.addLayout(synapsis_params_container)
        place_hidden_container.addLayout(dopamin_container)

        place_widget = QWidget()
        place_widget.setLayout(place_hidden_container)
        place_container = self.create_accordion_widget("Place", place_widget, True) #True: is already open at start
        #----------

        return place_container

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

    #creates a button (accordion header) and links it with given QWidget (accordion body), that gets hidden/shows when accordion header is clicked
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
        

def create_network_parameter_widget():
    """ Factory function to create and return a ConfigWidget instance. """
    return NetworkParameterWidget()
