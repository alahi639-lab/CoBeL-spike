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
        
        # Create subplots for sine and cosine waves
        self.ax_sin = self.figure.add_subplot(211)
        self.ax_cos = self.figure.add_subplot(212)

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
        self.x_data = []
        self.y_sin_data = []
        self.y_cos_data = []
        self.line_sin, = self.ax_sin.plot([], [], lw=2, label="sin wave")
        self.line_cos, = self.ax_cos.plot([], [], lw=2, label="cos wave")
        self.animation = None
        self.frame = 0

        # Set initial plot setup
        self.ax_sin.set_xlim(0, 10)
        self.ax_sin.set_ylim(-1, 1)
        self.ax_sin.legend()
        
        self.ax_cos.set_xlim(0, 10)
        self.ax_cos.set_ylim(-1, 1)
        self.ax_cos.legend()

    def start_animation(self):
        if self.animation is None:
            print("START")
            # Define FuncAnimation with an interval of 100 ms
            self.animation = FuncAnimation(self.figure, self.update_plot, init_func=self.init_plot, blit=True, interval=100)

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

    def init_plot(self):
        self.line_sin.set_data([], [])
        self.line_cos.set_data([], [])
        return self.line_sin, self.line_cos

    def update_plot(self, frame):
        # Update the x_data and y_data by appending new points
        new_x = self.frame * 0.1  # Increment x value
        new_y_sin = np.sin(new_x)  # Compute y value based on sin function
        new_y_cos = np.cos(new_x)  # Compute y value based on cos function
        
        self.x_data.append(new_x)
        self.y_sin_data.append(new_y_sin)
        self.y_cos_data.append(new_y_cos)
        
        # Update the plot data
        self.line_sin.set_data(self.x_data, self.y_sin_data)
        self.line_cos.set_data(self.x_data, self.y_cos_data)
        
        # Adjust the x-axis limits if necessary
        if new_x > self.ax_sin.get_xlim()[1]:
            self.ax_sin.set_xlim(0, new_x + 2)
            self.ax_cos.set_xlim(0, new_x + 2)
        
        # Increment the frame counter
        self.frame += 1
        
        return self.line_sin, self.line_cos

if __name__ == '__main__':
    app = QApplication(sys.argv)
    window = MatplotlibAnimation()
    window.show()
    sys.exit(app.exec_())
