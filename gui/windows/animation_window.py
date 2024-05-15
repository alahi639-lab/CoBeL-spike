from PyQt5.QtWidgets import QWidget, QVBoxLayout, QPushButton, QSizePolicy, QGridLayout, QLabel
from PyQt5.QtCore import Qt



class AnimationWindow(QWidget):
    def __init__(self):
        super().__init__()

        self.layout = QGridLayout()
        self.setLayout(self.layout)

    
    def addContentToAnimation(self, widget:QWidget, row:int, column:int, rowSpan:int=None, columnSpan:int=None):
        if rowSpan == columnSpan == None:
            self.layout.addWidget(widget, row, column)
        else:
            self.layout.addWidget(widget, row, column, rowSpan, columnSpan)


class BreakSection(QWidget):
    def __init__(self):
        super().__init__()
        
        self.layout = QVBoxLayout(self)
        
        # Add QLabel for text field
        self.info = QLabel("")
        self.info.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Preferred)
        self.info.setFixedSize(150, 250)
        self.info.setAlignment(Qt.AlignCenter)
        self.layout.addWidget(self.info)
        
        self.button = QPushButton()
        self.button.setFixedSize(150, 75)
        self.layout.addWidget(self.button)
        
        self.layout.setAlignment(self.button, Qt.AlignBottom)
        self.layout.setAlignment(self.info, Qt.AlignCenter)
        
        self.setLayout(self.layout)
        
        self.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Preferred)


    def addEventToButton(self, event):
        self.button.clicked.connect(event)
    
        
    def nameButton(self, name):
        self.button.setText(name)
    
    
    def addInfo(self):
        self.info.setText("The simulation is\n finished. Return\n to the main\n screen with the\n button below.")
    
    
    def clearInfo(self):
        self.info.setText("")    
