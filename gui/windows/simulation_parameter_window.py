from PyQt5.QtWidgets import QWidget, QVBoxLayout, QHBoxLayout, QLineEdit, QPushButton

class SimulationParameterWidget(QWidget):
    def __init__(self):
        super().__init__()
        self.init_ui()
    
    def init_ui(self):
        self.layout = QVBoxLayout(self)

        # TODO load them from the default json file
        self.input_fields = [
            {"label": "goal_shape", "default": "round"},
            {"label": "goal_size1", "default": "0.2"},
            {"label": "goal_x", "default": "0.5"},
            {"label": "goal_y", "default": "0.5"},
            {"label": "start_x", "default": "0.0"},
            {"label": "start_y", "default": "0.0"},
            {"label": "max_tr_dur", "default": "5000"}
        ]
        
        # Create the initial row of input widgets
        self.add_input_row(self.input_fields, True)
        self.add_add_button()
        
    def add_add_button(self):
        self.add_button = QPushButton("+")
        self.add_button.clicked.connect(self.on_add_clicked)
        self.layout.addWidget(self.add_button)

    def remove_add_button(self):
        self.layout.removeWidget(self.add_button)
        self.add_button.deleteLater()
    
    def add_input_row(self, fields, is_default=False):

        # Create a horizontal layout for the row
        row_layout = QHBoxLayout()
        for field in fields:
            # Create a QLineEdit, set default value if this is the initial row
            line_edit = QLineEdit()
            if is_default:
                line_edit.setText(field["default"])
            row_layout.addWidget(line_edit)
        
        # Add the row to the main layout
        self.layout.addLayout(row_layout)
    
    def on_add_clicked(self):
        # Remove the add button
        self.remove_add_button()
        # Add a new input row with empty values
        self.add_input_row(self.input_fields)
        # Add the add button back
        self.add_add_button()

def create_simulation_parameter_widget():
    """ Factory function to create and return a ConfigWidget instance. """
    return SimulationParameterWidget()
