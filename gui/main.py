from PyQt5.QtWidgets import QWidget, QHBoxLayout, QVBoxLayout, QMainWindow, QAction, QLabel, QStackedLayout
from PyQt5.QtCore import Qt
from windows.parameter_window import ParameterWindow, StartSection
from windows.animation_window import AnimationWindow, BreakSection



def createSingleExampleContent(content):
    simulation_layout = QVBoxLayout()
    label = QLabel(content)
    label.setAlignment(Qt.AlignCenter)
    simulation_layout.addWidget(label)
    
    widget = QWidget()
    widget.setLayout(simulation_layout)
    return widget


def createExampleContent(content):
    simulation_layout = QVBoxLayout()
    for i in range(100):
        label = QLabel(f"{i}: {content}")
        simulation_layout.addWidget(label)
    
    widget = QWidget()
    widget.setLayout(simulation_layout)
    return widget


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        
        self.setWindowTitle('CoBeL-spike')
        
        self.parameterWindow = ParameterWindow()
        self.startSection = StartSection()
        self.startSection.addEventToButton(self.setAnimationWindow)
        self.parameterView = QHBoxLayout()
        self.parameterView.addWidget(self.parameterWindow)
        self.parameterView.addWidget(self.startSection)
        self.parameterWidget = QWidget()
        self.parameterWidget.setLayout(self.parameterView)
        
        self.animationWindow = AnimationWindow()
        self.breakSection = BreakSection()
        self.breakSection.addEventToButton(self.setParameterWindow)
        self.animationView = QHBoxLayout()
        self.animationView.addWidget(self.animationWindow)
        self.animationView.addWidget(self.breakSection)
        self.animationWidget = QWidget()
        self.animationWidget.setLayout(self.animationView)
        
        self.main_layout = QStackedLayout()
        self.main_layout.addWidget(self.parameterWidget)
        self.main_layout.addWidget(self.animationWidget)
        
        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)  
        self.central_widget.setLayout(self.main_layout)
         
        self.createMenuBar()
        
        self.resize(800, 600)
        self.show()
        
    
    def setParameterWindow(self):
        self.main_layout.setCurrentIndex(0)


    def setAnimationWindow(self):
        self.main_layout.setCurrentIndex(1)
                
        
    def createMenuBar(self):
        # Create File menu
        file_menu = self.menuBar().addMenu('&File')
        parameter_selection_menu = self.menuBar().addMenu('&Parameter selection')

        self.addAction(file_menu, "&Quit", "Ctrl+Q", "Exit application", self.close)
        self.addAction(parameter_selection_menu, "&Simulation parameter", "Ctrl+U", "Selecting simulation parameter", self.parameterWindow.switchToSimulationParamater)
        self.addAction(parameter_selection_menu, "&Environment parameter", "Ctrl+I", "Selecting environment parameter", self.parameterWindow.switchToEnvironmentParameter)
        self.addAction(parameter_selection_menu, "&Network parameter", "Ctrl+O", "Selecting network parameter", self.parameterWindow.switchToNetworokParameter)
        self.addAction(parameter_selection_menu, "&Analysis parameter", "Ctrl+P", "Selecting analysis parameter", self.parameterWindow.switchToAnalysisParameter)
        
        
    def addAction(self, menu, name, shortcut, statusTip, trigger):
        action = QAction(name, self)
        action.setShortcut(shortcut)
        action.setStatusTip(statusTip)
        action.triggered.connect(trigger)

        menu.addAction(action)
    