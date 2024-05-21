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

from windows.network.network_plot import PlotCanvas
import utils.CobelSpikeOriginalParams as OriginalParameters

class NetworkParameterWidget(QWidget):
    def __init__(self, openfield_params_model):
        super().__init__()

        self.openfield_params_model = openfield_params_model
        self.init_ui()
    
    def init_ui(self):

        self.layout = QHBoxLayout(self)
        self.setLayout(self.layout)

        self.add_network_parameters()
        self.add_visualization()

        # network_tab_container = QHBoxLayout()
        # network_tab_container.addLayout(network_container)
        # network_tab_container.addWidget(img)


        # self.setLayout(network_tab_container)

    def add_network_parameters(self):
        
        network_parameter_layout = QVBoxLayout(self)
        reset_button = QPushButton("Reset Network Parameters")
        reset_button.clicked.connect(lambda: self.reset_network_parameters())
        self.scroll_area = QScrollArea()
        self.scroll_area.setWidgetResizable(True)
        #self.scroll_area.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        self.update_network_parameters()

        network_parameter_layout.addWidget(self.scroll_area)     
        network_parameter_layout.addWidget(reset_button, alignment=Qt.AlignRight)
        self.layout.addLayout(network_parameter_layout)

    def add_visualization(self):

        self.plot_widget = PlotCanvas(openfield_params_model=self.openfield_params_model, parent=self, width=10,height=10,dpi=60)
        self.layout.addWidget(self.plot_widget)
        self.update_plot()

    def update_plot(self):
        self.plot_widget.plot()

    def update_network_parameters(self):

        original_network_params = self.openfield_params_model.get_network_params()

        self.network_params_widget = QWidget()
        self.network_params_layout = QVBoxLayout(self.network_params_widget)
        self.network_params_layout.setAlignment(Qt.AlignTop)
        
        # place_container = self.create_place_accordion()
        # action_container = self.create_accordion_widget("Action", QWidget())
        # grid_container = self.create_accordion_widget("Grid", QWidget())
        # noise_container = self.create_accordion_widget("Noise", QWidget())
        # border_container = self.create_accordion_widget("Border", QWidget())

        # self.network_params_layout.addLayout(place_container)
        # self.network_params_layout.addLayout(action_container)
        # self.network_params_layout.addLayout(grid_container)
        # self.network_params_layout.addLayout(noise_container)
        # self.network_params_layout.addLayout(border_container)
        

        self.create_full_layout_from_dict(original_network_params, self.network_params_layout, "")

        self.scroll_area.setWidget(self.network_params_widget)

    def reset_network_parameters(self):
        self.openfield_params_model.reset_network_params()
        self.update_network_parameters()
        self.update_plot()

    #obsolet
    def create_place_accordion(self):
        place_hidden_container = QVBoxLayout()

        #get all nessecary params/dicts of params
        original_network_params = OriginalParameters.getAllNetworkParameters()
        self.ui_model = original_network_params
        place_model = original_network_params['place']['model']
        num_neurons = original_network_params['place']['num_neurons']
        cell_props = original_network_params['place']['cells_prop']
        syn_params = original_network_params['place']['syn_params']

        #create cell properties tab
        cell_properties_grid = QGridLayout()
        cell_properties_grid.setColumnStretch(0,1)
        for i, prop in enumerate(cell_props.keys()):
            cell_properties_grid.addWidget(QLabel(prop + ":  "), i, 0)
            prop_line_edit = QLineEdit(str(cell_props[prop]))
            prop_line_edit.editingFinished.connect(lambda le=prop_line_edit, p=prop: self.update_place_cells_properties(p, le.text()))
            cell_properties_grid.addWidget(prop_line_edit, i, 1, alignment=Qt.AlignRight)


        cell_properties_widget = QWidget()
        cell_properties_widget.setLayout(cell_properties_grid)
        cell_properties_container = self.create_accordion_widget("Cell Properties", cell_properties_widget, True)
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
        self.num_neurons_line_edit = QLineEdit(str(num_neurons), readOnly = True)
        place_grid.addWidget(self.num_neurons_line_edit, 1,1, alignment=Qt.AlignRight)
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
    
    #obsolet
    def update_place_cells_properties(self, changed_property, new_property_value):

        self.ui_model['place']['cells_prop'][changed_property] = new_property_value       
        self.ui_model['place']['num_neurons'] = str(int(self.ui_model['place']['cells_prop']['p_nrows']) * int(self.ui_model['place']['cells_prop']['p_ncols']))
        self.num_neurons_line_edit.setText(self.ui_model['place']['num_neurons'])
        
        self.update_plot()

    def update_param_dict(self, changed_property, new_property_value, property_parent_dict):

        prop = self.openfield_params_model.get_network_params()

        for d in property_parent_dict.split(","):
            if d == "":
                continue
            prop = prop[d]

        prop[changed_property] = new_property_value

        self.update_plot()

    def create_full_layout_from_dict(self, dictionary : dict, parent_layout, parent_dict):

        for key in dictionary.keys():             

            if type(dictionary[key]) is dict:
                open = False
                if key == "place":
                    open = True
                acc_layout = self.create_accordion_widget(key, QWidget(), open)
                self.create_full_layout_from_dict(dictionary[key], acc_layout.acc_body, parent_dict + "," + key)

                if type(parent_layout) is QWidget:
                    if(parent_layout.layout() is not None):
                        current_layout = parent_layout.layout()
                        current_layout.addLayout(acc_layout)
                    else:
                        current_layout = acc_layout

                    parent_layout.setLayout(current_layout)
                else:
                    parent_layout.addLayout(acc_layout)
            else:
                param_layout = QVBoxLayout()

                param_grid = QGridLayout()
                param_grid.setColumnStretch(0,1)
                param_grid.setAlignment(Qt.AlignRight)
                param_grid.addWidget(QLabel(key + ":  "), 0,0)
                line_edit = QLineEdit(str(dictionary[key]))
                line_edit.editingFinished.connect(lambda le = line_edit, prop = key, dictionary = parent_dict: self.update_param_dict(prop, le.text(), dictionary))
                param_grid.addWidget(line_edit, 0,1, alignment=Qt.AlignRight)

                param_layout.addLayout(param_grid)
                
                if type(parent_layout) is QWidget:

                    if(parent_layout.layout() is not None):
                        current_layout = parent_layout.layout()
                        current_layout.addLayout(param_layout)
                    else:
                        current_layout = param_layout

                    parent_layout.setLayout(current_layout)
                else:
                    param_grid.setContentsMargins(0,0,10,0)
                    parent_layout.addLayout(param_layout)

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

        vContainer.acc_body = acc_body_widget

        if acc_open:
            vContainer.acc_button = QPushButton("▼ " + acc_title, objectName='accordionHeaderButton')
        else:
            vContainer.acc_button = QPushButton("▶ " + acc_title, objectName='accordionHeaderButton')
        
        vContainer.acc_body.setContentsMargins(50,0,0,0)
        vContainer.acc_body.setHidden(acc_open)

        vContainer.acc_button.clicked.connect(lambda: self.on_accordion_clicked(vContainer.acc_body, vContainer.acc_button))
        self.on_accordion_clicked(vContainer.acc_body, vContainer.acc_button)
        vContainer.addWidget(vContainer.acc_button)
        vContainer.addWidget(vContainer.acc_body)

        return vContainer
        

def create_network_parameter_widget():
    """ Factory function to create and return a ConfigWidget instance. """
    return NetworkParameterWidget()
