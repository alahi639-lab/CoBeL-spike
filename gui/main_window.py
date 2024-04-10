from PyQt5.QtWidgets import QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QMainWindow, QLineEdit, QLabel, QScrollArea, QTabWidget, QSizePolicy, QAction
from PyQt5.QtCore import Qt, QProcess
import subprocess
import shlex
import os
     
        
class StartSection(QWidget):
    def __init__(self):
        super().__init__()
        
        self.initUI()

    def onStartButtonClicked(self):
        #print(a)
        print("Executing process.")
        self.p = QProcess()  # Keep a reference to the QProcess (e.g. on self) while it's running.

        self.p.readyReadStandardOutput.connect(self.handle_stdout)
        self.p.readyReadStandardError.connect(self.handle_stderr)
        self.p.stateChanged.connect(self.handle_state)
        self.p.finished.connect(self.process_finished)  

        self.p.start("python3", ['gui/app.py'])
        #self.p.start("/bin/bash", ["openfield/run_sim_openfield_recursive.sh"])

    def handle_stderr(self):
        data = self.p.readAllStandardError()
        stderr = bytes(data).decode("utf8")
        print(stderr)

    def handle_stdout(self):
        data = self.p.readAllStandardOutput()
        stdout = bytes(data).decode("utf8")
        print(stdout)

    def handle_state(self, state):
        states = {
            QProcess.NotRunning: 'Not running',
            QProcess.Starting: 'Starting',
            QProcess.Running: 'Running',
        }
        state_name = states[state]
        print(f"State changed: {state_name}")

    def process_finished(self):
        print("Process finished.")
        self.p = None





    
    def initUI(self):
        self.layout = QVBoxLayout(self)
        
        self.layout.setAlignment(Qt.AlignBottom)
        
        self.start_button = QPushButton('Start')
        self.start_button.setFixedSize(125, 75)
        self.start_button.clicked.connect(self.onStartButtonClicked)

        self.start_seed = QLineEdit()
        self.start_seed.setFixedWidth(self.start_button.width())
        self.start_seed.setPlaceholderText("Start seed")
        
        self.end_seed = QLineEdit()
        self.end_seed.setFixedWidth(self.start_button.width())
        self.end_seed.setPlaceholderText("End seed")
        
        self.layout.addWidget(self.start_seed)
        self.layout.addWidget(self.end_seed)
        self.layout.addWidget(self.start_button)
        
        self.setLayout(self.layout)
        
        self.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Preferred)


class MainView(QWidget):
    def __init__(self):
        super().__init__()
        
        self.initUI()
        
        self.add_simulation_parameter()
        self.add_environemnt_parameter()
  
    
    def initUI(self):
        self.layout = QVBoxLayout(self)
        
        self.tab_widget = QTabWidget()
        self.layout.addWidget(self.tab_widget)
        
        self.simulation_parameter_area = QScrollArea()
        self.simulation_parameter_area.setWidgetResizable(True)
        self.tab_widget.addTab(self.simulation_parameter_area, "Simulation")
        
        self.environment_parameter_area = QScrollArea()
        self.environment_parameter_area.setWidgetResizable(True)
        self.tab_widget.addTab(self.environment_parameter_area, "Environment")
        
        self.network_parameter_area = QScrollArea()
        self.network_parameter_area.setWidgetResizable(True)
        self.tab_widget.addTab(self.network_parameter_area, "Network")
        
        self.analysis_parameter_area = QScrollArea()
        self.analysis_parameter_area.setWidgetResizable(True)
        self.tab_widget.addTab(self.analysis_parameter_area, "Analysis")
        
    
    def switchToSimulationParamater(self):
        self.tab_widget.setCurrentWidget(self.simulation_parameter_area)
    
    
    def switchToEnvironmentParameter(self):
        self.tab_widget.setCurrentWidget(self.environment_parameter_area)
    
    
    def switchToNetworokParameter(self):
        self.tab_widget.setCurrentWidget(self.network_parameter_area)
    
    
    def switchToAnalysisParameter(self):
        self.tab_widget.setCurrentWidget(self.analysis_parameter_area)
        
    
    def add_simulation_parameter(self):
        simulation_layout = QVBoxLayout()
        for i in range(100):
            label = QLabel(f"{i}: Simulation")
            simulation_layout.addWidget(label)
        
        widget = QWidget()
        widget.setLayout(simulation_layout)
        
        self.simulation_parameter_area.setWidget(widget)
        

    def add_environemnt_parameter(self):
        enviroment_layout = QVBoxLayout()
        for i in range(100):
            label = QLabel(f"{i}: Environment")
            enviroment_layout.addWidget(label)
        
        widget = QWidget()
        widget.setLayout(enviroment_layout)
        
        self.environment_parameter_area.setWidget(widget)
    

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()

        self.initUI()
        self.createMenuBar()
        
        self.resize(800, 600)
        self.show()


    def initUI(self):
        self.setWindowTitle('CoBeL-spike')
        
        self.main_layout = QHBoxLayout()
        
        self.start_section = StartSection()
        self.main_view = MainView()
        
        self.main_layout.addWidget(self.main_view)
        self.main_layout.addWidget(self.start_section)

        self.central_widget = QWidget()
        self.central_widget.setLayout(self.main_layout)

        self.setCentralWidget(self.central_widget)       
        
        
    def createMenuBar(self):
        # Create File menu
        file_menu = self.menuBar().addMenu('&File')
        parameter_selection_menu = self.menuBar().addMenu('&Parameter selection')

        self.addAction(file_menu, "&Quit", "Ctrl+Q", "Exit application", self.close)
        self.addAction(parameter_selection_menu, "&Simulation parameter", "Ctrl+U", "Selecting simulation parameter", self.main_view.switchToSimulationParamater)
        self.addAction(parameter_selection_menu, "&Environment parameter", "Ctrl+I", "Selecting environment parameter", self.main_view.switchToEnvironmentParameter)
        self.addAction(parameter_selection_menu, "&Network parameter", "Ctrl+O", "Selecting network parameter", self.main_view.switchToNetworokParameter)
        self.addAction(parameter_selection_menu, "&Analysis parameter", "Ctrl+P", "Selecting analysis parameter", self.main_view.switchToAnalysisParameter)
        
        
    def addAction(self, menu, name, shortcut, statusTip, trigger):
        action = QAction(name, self)
        action.setShortcut(shortcut)
        action.setStatusTip(statusTip)
        action.triggered.connect(trigger)

        menu.addAction(action)
    
    