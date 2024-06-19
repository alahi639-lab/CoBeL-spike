from PyQt5.QtWidgets import QWidget, QHBoxLayout, QVBoxLayout, QMainWindow, QAction, QLabel, QStackedLayout, QApplication
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QIcon
import subprocess
import threading
import time
import signal
import os
import sys



import windows.models.openfield_parameter_model as OpenfieldParametersModel
from windows.analysis import analysis_view
from windows.network import network_view
from windows.environment import environment_view
from windows.simulation import sim_view, sim_controller
from windows.parameter_window import ParameterWindow, StartSection
from windows.animation_window import AnimationWindow, BreakSection
from windows.animations.trajectory_animation import TrajectoryAnimation, FiringRateAnimation
from stylesheet import stylesheet


#Obsolet?
def createSingleExampleContent(content):
    simulation_layout = QVBoxLayout()
    label = QLabel(content)
    label.setAlignment(Qt.AlignCenter)
    simulation_layout.addWidget(label)
    
    widget = QWidget()
    widget.setLayout(simulation_layout)
    return widget

#Obsolet
def recursive_items(dictionary):
    for key, value in dictionary.items():
        if type(value) is dict:
            yield from recursive_items(value)
        else:
            yield (key, value)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        
        self.menuBarMenus = []
        
        self.setWindowTitle('CoBeL-spike')
        
        # Parameter view construction
        self.parameterWindow = ParameterWindow()
        self.startSection = StartSection()
        self.startSection.addEventToButton(self.setAnimationWindow)
        self.parameterView = QHBoxLayout()
        self.parameterView.addWidget(self.parameterWindow)
        self.parameterView.addWidget(self.startSection)
        self.parameterWidget = QWidget()
        self.parameterWidget.setLayout(self.parameterView)

        #Create Openfield Params Model
        self.openfield_params_model = OpenfieldParametersModel.OpenfieldParams()
        
        # Create simulation params in the parameter view
        self.simulation_params_view = sim_view.SimulationParameterWidget()
        self.simulation_controller = sim_controller.SimulationController(self.simulation_params_view)
        self.parameterWindow.addContentToSimulation(self.simulation_params_view)
        
        # Create simulation params in the parameter view
        self.simulation_params_view = sim_view.SimulationParameterWidget()
        sim_controller.SimulationController(self.simulation_params_view)
        self.parameterWindow.addContentToSimulation(self.simulation_params_view)
        
        # Create network params in the parameter view
        self.network_params_view = network_view.NetworkParameterWidget(self.openfield_params_model)
        self.parameterWindow.addContentToNetwork(self.network_params_view)
        
        # Create environment params in paramter view
        self.environment_params_view = environment_view.EnvironmentParameterWidget(self.openfield_params_model, self.simulation_controller)
        self.parameterWindow.addContentToEnvironment(self.environment_params_view)
        
        # Create analysis params in parameter view
        self.analyis_params_view = analysis_view.AnalysisParameterWidget()
        self.parameterWindow.addcontentToAnalysis(self.analyis_params_view)
        
        
        # Animation view construction
        self.animationWindow = AnimationWindow()
        self.breakSection = BreakSection()
        self.breakSection.addEventToButton(self.setParameterWindow)
        self.animationView = QHBoxLayout()
        self.animationView.addWidget(self.animationWindow)
        self.animationView.addWidget(self.breakSection)
        self.animationWidget = QWidget()
        self.animationWidget.setLayout(self.animationView)
        
        # Putting both views together
        self.main_layout = QStackedLayout()
        self.main_layout.addWidget(self.parameterWidget)
        self.main_layout.addWidget(self.animationWidget)
        
        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)  
        self.central_widget.setLayout(self.main_layout)
         
        self.setParameterMenuBar()
        
        self.resize(1400, 800)
        self.show()
        
    
    def setParameterWindow(self):
        self.main_layout.setCurrentIndex(0)
        self.removeMenuBar()
        self.setParameterMenuBar()
        
        self.trajectory_animation.stop_animation()
        self.trajectory_animation.stop_listening()
        del self.trajectory_animation
        
        self.place_cells_fr_anim.stop_animation()
        self.place_cells_fr_anim.stop_listening()
        del self.place_cells_fr_anim
        
        if not self.simulation_finished:
            self.stopListening()
            os.killpg(os.getpgid(self.process.pid), signal.SIGKILL)


    def setAnimationWindow(self):
        if self.analyis_params_view.checkFile():
            return
        
        # check the content in the text boxes
        startSeed = self.startSection.readStart()
        endSeed = self.startSection.readEnd()
        
        
        if not self.startSection.checkSeed(startSeed, "The start seed must be an integer"):
            return
        
        if not self.startSection.checkSeed(endSeed, "The end seed must be an integer"):
            return
        
        startSeed = int(startSeed)
        endSeed = int(endSeed)
        
        if not self.startSection.checkSeedRatio(startSeed, endSeed, "The start seed must be smaller than the end seed"):
            return
        
        self.analyis_params_view.saveFile()
        
        self.startSection.clearStart()
        self.startSection.clearEnd()
        
        self.breakSection.nameButton('Break')
        self.breakSection.clearInfo()

        self.main_layout.setCurrentIndex(1)
        self.removeMenuBar()
        self.setAnimationMenuBar()
        
        # Set the trajectory animation
        self.trajectory_animation = TrajectoryAnimation()
        self.animationWindow.addContentToAnimation(self.trajectory_animation, 0, 0)
        self.trajectory_animation.start_listening_to_port()
        self.trajectory_animation.start_animation()
        
        # Set the Firing Rate Animation for the place cells
        self.place_cells_fr_anim = FiringRateAnimation("/cobel-spike/data/test", "place-0.gdf", "placeID_pos.dat", startSeed, 10000, 10, 500, 1000)
        self.animationWindow.addContentToAnimation(self.place_cells_fr_anim, 0, 1)
        self.place_cells_fr_anim.start_listening()
        self.place_cells_fr_anim.start_animation(self.trajectory_animation.get_current_time)
        
        # Start the simulation
        self.simulation_finished = False
        self.process = subprocess.Popen(
            f"./run_sim_openfield_recursive.sh {startSeed} {endSeed}",
            shell=True,
            text=True,
            preexec_fn=os.setsid
        )
        self.startListenToAnimation()
                
        
    def setParameterMenuBar(self):
        # Create File menu
        file_menu = self.menuBar().addMenu('&File')
        parameter_selection_menu = self.menuBar().addMenu('&Parameter selection')

        self.addAction(file_menu, "&Quit", "Ctrl+Q", "Exit application", self.close)
        self.addAction(file_menu, "&Start simulation", "Ctrl+shift+Enter", "Start simulation", self.startSection.start_button.click)
        self.addAction(parameter_selection_menu, "&Switch to next parameter section", "CTRL+shift+right", "Next parameter selection", self.parameterWindow.nextTab)
        self.addAction(parameter_selection_menu, "&Switch to previous parameter section", "CTRL+shift+left", "Previous parameter selection", self.parameterWindow.prevTab)
        
        self.menuBarMenus.append(file_menu)
        self.menuBarMenus.append(parameter_selection_menu)
    
    
    def setAnimationMenuBar(self):
        file_menu = self.menuBar().addMenu('&File')
        
        self.addAction(file_menu, "&Quit", "Ctrl+Q", "Exit application", self.close)
        self.addAction(file_menu, "&Break simulation", "Ctrl+shift+b", "Break simulation", self.breakSection.button.click)
        
        self.menuBarMenus.append(file_menu)
    
    
    def removeMenuBar(self):
        while self.menuBarMenus:
            menu = self.menuBarMenus.pop()
            
            for action in menu.actions():
                menu.removeAction(action)
            
            self.menuBar().removeAction(menu.menuAction())
       
        
    def addAction(self, menu, name, shortcut, statusTip, trigger):
        action = QAction(name, self)
        action.setShortcut(shortcut)
        action.setStatusTip(statusTip)
        action.triggered.connect(trigger)

        menu.addAction(action)
    
    
    def listenAnimation(self):
        self.listening = True
        
        while self.listening:
            if self.process.poll() is None:
                time.sleep(0.5)
            else:
                self.breakSection.nameButton('Return')
                self.breakSection.addInfo()
                self.trajectory_animation.stop_listening()
                self.place_cells_fr_anim.stop_listening()
                self.simulation_finished = True
                break
    
    
    def startListenToAnimation(self):
        # Start listening to port for data
        self.animation_thread = threading.Thread(target=self.listenAnimation)
        self.animation_thread.daemon = True
        self.animation_thread.start()
    
    
    def stopListening(self):
        self.listening = False
        self.animation_thread.join()



def main():
    app = QApplication(sys.argv)
    app.setStyleSheet(stylesheet)
    app.setWindowIcon(QIcon('../gui/resources/icons/app_icon.png'))
    window = MainWindow()
    

    window.animationWindow.addContentToAnimation(createSingleExampleContent("Animation3"), 0, 2)
    window.animationWindow.addContentToAnimation(createSingleExampleContent("Animation4"), 1, 0)
    window.animationWindow.addContentToAnimation(createSingleExampleContent("Animation5"), 1, 1)
    window.animationWindow.addContentToAnimation(createSingleExampleContent("Animation6"), 1, 2)
    
    sys.exit(app.exec_())



if __name__ == '__main__':
    main()
    