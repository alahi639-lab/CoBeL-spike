from PyQt5.QtWidgets import QWidget, QVBoxLayout, QLabel, QPushButton, QToolButton, QHBoxLayout, QCheckBox, QLineEdit, QSpacerItem, QSizePolicy
from PyQt5 import QtCore, QtGui, QtWidgets
import os
import json


class CheckBoxWidget(QWidget):
    def __init__(self, name:str, state:bool, keys:list):
        super(CheckBoxWidget, self).__init__()
        
        self.name = name
        self.state = state
        self.keys = keys
        
        self.label = QLabel(name)
        self.checkbox = QCheckBox()
        self.checkbox.setChecked(state)
        
        self.layout = QHBoxLayout()
        self.layout.addWidget(self.label)
        self.layout.addStretch(1)  # Add stretchable space
        self.layout.addWidget(self.checkbox)
        self.setLayout(self.layout)
        
    
    def return_keys(self):
        return self.keys
    
    def return_state(self):
        return self.state
    
    def return_name(self):
        return self.name
    
    def set_state(self, state):
        self.state = state
        self.layout.setChecked(self.state)


class TextBoxWidget(QWidget):
    def __init__(self, name:str, content:str, keys:list, type_f:type = str):
        super(TextBoxWidget, self).__init__()
        
        self.name = name
        self.content = content
        self.keys = keys
        self.type_f = type_f
        
        self.label = QLabel(name)
        self.line_edit = QLineEdit()
        self.line_edit.setText(str(content))
        
        self.layout = QHBoxLayout()
        self.layout.addWidget(self.label)
        self.layout.addStretch(1)  # Add stretchable space
        self.layout.addWidget(self.line_edit)
        self.setLayout(self.layout)
    
    
    def return_keys(self):
        return self.keys
    
    def return_content(self):
        return self.type_f(self.content)
    
    def return_name(self):
        return self.name
    
    def set_text(self, text):
        self.content = text
        self.layout.setText(str(self.content))


class CollapsibleWidget(QWidget):
    def __init__(self, title, content_layout):
        super(CollapsibleWidget, self).__init__()
        
        self.title = title
        self.checked = False
        
        self.content_area = QWidget()
        self.content_area.setVisible(self.checked)
        self.content_area.setLayout(content_layout)
        
        self.toggle_button = QPushButton("▶ " + self.title, objectName='accordionHeaderButton')
        self.toggle_button.clicked.connect(lambda: self.collapse() if self.checked else self.expand())

        layout = QVBoxLayout()
        layout.addWidget(self.toggle_button)
        layout.addWidget(self.content_area)
        self.setLayout(layout)


    def collapse(self):
        self.checked = False
        self.toggle_button.setText("▶ " + self.title)
        self.content_area.setVisible(self.checked)
    
    
    def expand(self):
        self.checked = True
        self.toggle_button.setText("▼ " + self.title)
        self.content_area.setVisible(self.checked)


class AnalysisParameterWidget(QWidget):
    def __init__(self):
        super().__init__()
        
        # Set paths to the analysis configs
        self.path_analysis_file_orig = "original_params/original_analysis_config.json"
        self.path_analysis_file = "analysis_config.json"
        
        self.param_widgets = []
        self.collapsible_widgets = []
        
        self.layout = QVBoxLayout(self)
        self.setLayout(self.layout)
        
        self.setAnalysisFile()
        self.readFile()
        self.createParamsViewFromFile()
        self.createButtons()
    
    
    def createButtons(self):
        # Create a QHBoxLayout for the buttons
        self.button_layout = QHBoxLayout()

        # Add a spacer to push buttons to the right
        spacer = QSpacerItem(40, 20, QSizePolicy.Expanding, QSizePolicy.Minimum)
        self.button_layout.addItem(spacer)

        # Create buttons
        self.expand_button = QPushButton("Expand all")
        self.collapse_button = QPushButton("Collapse all")
        self.reset_button = QPushButton("Reset")
        
        self.expand_button.clicked.connect(self.expandAll)
        self.collapse_button.clicked.connect(self.collapseAll)
        self.reset_button.clicked.connect(self.reset)

        # Add buttons to the button_layout
        self.button_layout.addWidget(self.expand_button)
        self.button_layout.addWidget(self.collapse_button)
        self.button_layout.addWidget(self.reset_button)
        
        self.layout.addLayout(self.button_layout)
    
    
    def expandAll(self):
        for widget in self.collapsible_widgets:
            widget.expand()
    
    
    def collapseAll(self):
        for widget in self.collapsible_widgets:
            widget.collapse()
    
    
    def reset(self):
        print("Still needs to be implemented")
        pass
        
    
    def setAnalysisFile(self):
        if os.path.exists(self.path_analysis_file):
            self.file_path = self.path_analysis_file
            return

        self.file_path = self.path_analysis_file_orig


    def readFile(self):
        with open(self.file_path, 'r') as f:
            self.file = json.load(f)
    
    
    def resetAnalysisConfigs(self):
        if os.path.exists(self.path_analysis_file):
            os.remove(self.path_analysis_file)
            self.setAnalysisFile()
            self.readFile()
    
    
    def createParamsViewFromFile(self):
        for key, value in self.file.items():
            layout = QVBoxLayout()
            
            for param_name, param in value.items():
                if type(param) in [str, float, int]:
                    widget = TextBoxWidget(param_name, param, [key, param_name], type(param))
                    self.param_widgets.append(widget)
                    layout.addWidget(widget)
                elif type(param) == bool:
                    widget = CheckBoxWidget(param_name, param, [key, param_name])
                    self.param_widgets.append(widget)
                    layout.addWidget(widget)
                else:
                    # print(type(param))
                    pass
            
            widget = CollapsibleWidget(title=key, content_layout=layout)
            self.collapsible_widgets.append(widget)
            self.layout.addWidget(widget)
            
        