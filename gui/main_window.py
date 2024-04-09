from PyQt5.QtWidgets import QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QMainWindow, QLineEdit, QLabel, QScrollArea, QTabWidget, QSizePolicy
from PyQt5.QtCore import Qt
     
        
class StartSection(QWidget):
    def __init__(self):
        super().__init__()
        
        self.initUI()
    
    def initUI(self):
        self.layout = QVBoxLayout(self)
        
        self.layout.setAlignment(Qt.AlignBottom)
        
        self.start_button = QPushButton('Start')
        self.start_button.setFixedSize(125, 75)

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
        
        self.resize(800, 600)

        self.show()
    
    