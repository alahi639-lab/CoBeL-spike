import sys
from PyQt5.QtWidgets import QApplication, QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QMainWindow, QLineEdit, QLabel, QScrollArea



class ParamSelectors(QWidget):
    def __init__(self):
        super().__init__()
        
        self.initUI()
    
    def initUI(self):
        self.layout = QHBoxLayout()

        self.network_params = QPushButton('Network parameters')
        self.simulation_params = QPushButton('Simulation parameters')
        self.environment_params = QPushButton('Environment parameters')
        self.analysis_params = QPushButton('Analysis configurations')
        
        self.layout.addWidget(self.network_params)
        self.layout.addWidget(self.simulation_params)
        self.layout.addWidget(self.environment_params)
        self.layout.addWidget(self.analysis_params)

        # Set layout for the widget
        self.setLayout(self.layout)
        
        
class StartSection(QWidget):
    def __init__(self):
        super().__init__()
        
        self.initUI()
    
    def initUI(self):
        self.layout = QHBoxLayout()

        self.start_seed = QLineEdit()
        self.end_seed = QLineEdit()
        self.start_button = QPushButton('Start')
        
        self.layout.addWidget(self.start_seed)
        self.layout.addWidget(self.end_seed)
        self.layout.addWidget(self.start_button)

        # Set layout for the widget
        self.setLayout(self.layout)


class ExampleSection(QWidget):
    def __init__(self):
        super().__init__()
        self.initUI()

    def initUI(self):
        self.layout = QVBoxLayout(self)
        self.labels = []
        
        for i in range(100):
            label = QLabel(f"{i}: Hier könnte ihr Text stehen")
            self.labels.append(label)
            self.layout.addWidget(label)

    def changeContent(self, content):
        for i, label in enumerate(self.labels):
            label.setText(f"{content} {i}")


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()

        self.initUI()

    def initUI(self):
        self.setWindowTitle('CoBeL-spike')
        self.main_layout = QVBoxLayout()
        
        self.example_section = ExampleSection()
        self.example_content = QScrollArea()
        self.example_content.setWidgetResizable(True) 
        self.example_content.setWidget(self.example_section)
        self.main_layout.addWidget(self.example_content)
        
        self.param_selector = ParamSelectors()
        self.main_layout.addWidget(self.param_selector)

        self.start_section = StartSection()
        self.main_layout.addWidget(self.start_section)

        self.central_widget = QWidget()
        self.central_widget.setLayout(self.main_layout)

        self.setCentralWidget(self.central_widget)

        self.show()

if __name__ == '__main__':
    app = QApplication(sys.argv)
    window = MainWindow()
    sys.exit(app.exec_())
