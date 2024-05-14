import sys
from PyQt5.QtWidgets import QApplication
from PyQt5.QtGui import QIcon
from main import MainWindow, createExampleContent, createSingleExampleContent
from windows.network_parameter_window import create_network_parameter_widget
from windows.environment_parameter_window import create_environment_parameter_widget
from windows.simulation import sim_view, sim_controller, sim_model
from stylesheet import stylesheet


def main():


    app = QApplication(sys.argv)
    app.setStyleSheet(stylesheet)
    app.setWindowIcon(QIcon('gui/resources/icons/app_icon.png'))
    window = MainWindow()

    simulation_params_model = sim_model.SimulationParams()
    simulation_params_view = sim_view.SimulationParameterWidget()
    sim_params_controller = sim_controller.SimulationController(simulation_params_model, simulation_params_view)
    sim_params = sim_params_controller.get_ui_model()
    print(sim_params)

    window.parameterWindow.addContentToSimulation(simulation_params_view)
    window.parameterWindow.addContentToEnvironment(create_environment_parameter_widget())
    window.parameterWindow.addContentToNetwork(create_network_parameter_widget())
    window.parameterWindow.addcontentToAnalysis(createExampleContent("Analysis"))
    #window.animationWindow.addContentToAnimation(createSingleExampleContent("Animation1"), 0, 0)
    window.animationWindow.addContentToAnimation(createSingleExampleContent("Animation2"), 0, 1)
    window.animationWindow.addContentToAnimation(createSingleExampleContent("Animation3"), 0, 2)
    window.animationWindow.addContentToAnimation(createSingleExampleContent("Animation4"), 1, 0)
    window.animationWindow.addContentToAnimation(createSingleExampleContent("Animation5"), 1, 1)
    window.animationWindow.addContentToAnimation(createSingleExampleContent("Animation6"), 1, 2)
    
    sys.exit(app.exec_())



if __name__ == '__main__':
    main()