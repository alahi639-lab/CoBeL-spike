from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import matplotlib.pyplot as plt

class PlotCanvas(FigureCanvas):
    def __init__(self, parent=None, width=5, height=5, dpi=100):
        self.fig = Figure(figsize=(width, height), dpi=dpi)
        self.axes = self.fig.add_subplot(111)
        super().__init__(self.fig)
        self.setParent(parent)

    def plot(self, ui_model):
        # Clear the previous plot
        self.axes.clear()
        #print(ui_model)

        # Set plot boundaries
        self.axes.set_xlim(-1, 1)
        self.axes.set_ylim(-1, 1)

        # Enforce equal aspect ratio
        self.axes.set_aspect('equal', adjustable='box')

        p_nrows = int(ui_model['place']['cells_prop']['p_nrows'])
        p_ncols = int(ui_model['place']['cells_prop']['p_ncols'])

        for i in range(0,p_nrows):
            for j in range(0,p_ncols):
                self.axes.plot(self.axes.get_xlim()[0] + i*2/p_nrows + 1/p_nrows, self.axes.get_ylim()[0] + j*2/p_ncols + 1/p_ncols,'o', color = 'r', label=str(p_nrows*p_ncols) + " Place Cells" if i == 0 and j==0 else "")


        self.axes.plot(0,0,'o', color = 'g', markersize=10, label='Starting Position')

        # Add labels and legend
        self.axes.set_xlabel("X")
        self.axes.set_ylabel("Y")
        self.axes.set_title("Location of Cells")
        self.axes.legend()

        # Draw the canvas
        self.draw()
