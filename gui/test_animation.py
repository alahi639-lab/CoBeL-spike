import sys
import numpy as np
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from PyQt5.QtWidgets import QMainWindow, QApplication, QVBoxLayout, QWidget, QPushButton
from matplotlib.animation import FuncAnimation

class MatplotlibAnimation(QMainWindow):
    def __init__(self):
        super().__init__()

        self.setWindowTitle("Matplotlib Animation with PyQt5")
        self.setGeometry(100, 100, 800, 600)

        # Create the Matplotlib figure and canvas
        self.figure = Figure()
        self.canvas = FigureCanvas(self.figure)
        self.ax = self.figure.add_subplot(111)

        # Add a PyQt5 button to start/stop the animation
        self.button = QPushButton('Start/Stop Animation')
        self.button.clicked.connect(self.toggle_animation)

        # Create a layout for the main widget
        layout = QVBoxLayout()
        layout.addWidget(self.canvas)
        layout.addWidget(self.button)

        # Create the central widget and set the layout
        central_widget = QWidget()
        central_widget.setLayout(layout)
        self.setCentralWidget(central_widget)

        # Initialize variables for the animation
        self.x_data = np.linspace(0, 10, 100)
        self.y_data = np.sin(self.x_data)
        self.line, = self.ax.plot([], [], lw=2)
        self.animation = None

    def start_animation(self):
        if self.animation is None:
            self.animation = FuncAnimation(self.figure, self.update_plot, frames=100, interval=50)

    def stop_animation(self):
        if self.animation is not None:
            self.animation.event_source.stop()
            self.animation = None

    def toggle_animation(self):
        if self.animation is None:
            self.start_animation()
            self.button.setText('Stop Animation')
        else:
            self.stop_animation()
            self.button.setText('Start Animation')

    def update_plot(self, frame):
        self.ax.clear()
        self.ax.plot(self.x_data[:frame], self.y_data[:frame], lw=2)
        self.ax.set_xlim(0, 10)
        self.ax.set_ylim(-1, 1)
        self.canvas.draw()

if __name__ == '__main__':
    app = QApplication(sys.argv)
    window = MatplotlibAnimation()
    window.show()
    sys.exit(app.exec_())
