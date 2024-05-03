import sys
from PyQt5.QtWidgets import QApplication
from PyQt5.QtGui import QIcon
from main import MainWindow, createExampleContent, createSingleExampleContent
from windows.simulation_parameter_window import create_simulation_parameter_widget
from windows.network_parameter_window import create_network_parameter_widget
from windows.environment_parameter_window import create_environment_parameter_widget
from stylesheet import stylesheet



if __name__ == '__main__':
    app = QApplication(sys.argv)
    app.setStyleSheet(stylesheet)
    app.setWindowIcon(QIcon('gui/resources/icons/app_icon.png'))
    window = MainWindow()

    window.parameterWindow.addContentToSimulation(create_simulation_parameter_widget())
    window.parameterWindow.addContentToEnvironment(create_environment_parameter_widget())
    window.parameterWindow.addContentToNetwork(create_network_parameter_widget())
    window.parameterWindow.addcontentToAnalysis(createExampleContent("Analysis"))
    window.animationWindow.addContentToAnimation(createSingleExampleContent("Animation1"), 0, 0)
    window.animationWindow.addContentToAnimation(createSingleExampleContent("Animation2"), 0, 1)
    window.animationWindow.addContentToAnimation(createSingleExampleContent("Animation3"), 0, 2)
    window.animationWindow.addContentToAnimation(createSingleExampleContent("Animation4"), 1, 0)
    window.animationWindow.addContentToAnimation(createSingleExampleContent("Animation5"), 1, 1)
    window.animationWindow.addContentToAnimation(createSingleExampleContent("Animation6"), 1, 2)
    
    sys.exit(app.exec_())
