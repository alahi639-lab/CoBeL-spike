from PyQt5.QtWidgets import QWidget, QVBoxLayout, QPushButton, QSizePolicy, QGridLayout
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
        
        self.layout.setAlignment(Qt.AlignBottom)
        
        self.break_button = QPushButton('Break')
        self.break_button.setFixedSize(125, 75)
        
        self.layout.addWidget(self.break_button)
        
        self.setLayout(self.layout)
        
        self.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Preferred)


    def addEventToButton(self, event):
        self.break_button.clicked.connect(event)
