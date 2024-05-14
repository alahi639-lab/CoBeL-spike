from PyQt5.QtCore import Qt
from PyQt5.QtGui import QPixmap, QPalette, QColor
from PyQt5.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QLabel,
    QLineEdit,
    QListWidget,
    QMainWindow,
    QSlider,
    QSpinBox,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QGridLayout,
    QPushButton,
    QStyle
)

import utils.CobelSpikeOriginalParams as OriginalParameters

class EnvironmentParameterWidget(QWidget):
    def __init__(self):
        super().__init__()
        self.init_ui()
    
    def init_ui(self):

        original_env_params = OriginalParameters.getAllEnvParameters()
        env_container = QVBoxLayout()

        #self.create_view_recursive_from_dict(original_env_params, None)
        
        for key, value in original_env_params.items():
            if type(value) is dict:

                acc_body_container = QVBoxLayout()
                for k, v in value.items():
                    if type(v) is dict:
                        params_acc_container = self.create_accordion_widget(k, QWidget())
                        acc_body_container.addLayout(params_acc_container)
                    else:
                        param_grid = QGridLayout()
                        param_grid.setColumnStretch(0,1)
                        param_grid.addWidget(QLabel(k + ":  "), 0,0)
                        param_grid.addWidget(QLineEdit(str(v)), 0,1, alignment=Qt.AlignRight)
                        acc_body_container.addLayout(param_grid)

                acc_body_widget = QWidget()
                acc_body_widget.setLayout(acc_body_container)
                params_acc_container = self.create_accordion_widget(key, acc_body_widget)
                env_container.addLayout(params_acc_container)
            else: 
                param_grid = QGridLayout()
                param_grid.setContentsMargins(0,0,10,0)
                param_grid.addWidget(QLabel(key + ":  "), 0,0)
                param_grid.addWidget(QLineEdit(str(value)), 0,1, alignment=Qt.AlignRight)
                env_container.addLayout(param_grid)

        env_container.setAlignment(Qt.AlignTop)

        img_pixmap = QPixmap('gui/resources/imgs/network_params.png')
        img = QLabel()
        img.setMargin(50)
        img.setPixmap(img_pixmap)

        env_tab_container = QHBoxLayout()
        env_tab_container.addLayout(env_container)
        env_tab_container.addWidget(img)

        self.setLayout(env_tab_container)

    def on_accordion_clicked(self,acc_body, acc_button):
        acc_body.setHidden(not acc_body.isHidden())

        pixmapiOpen = getattr(QStyle, "SP_TitleBarUnshadeButton")
        iconOpen = self.style().standardIcon(pixmapiOpen)
        pixmapiClosed = getattr(QStyle, "SP_MediaPlay")
        iconClosed = self.style().standardIcon(pixmapiClosed)

        if acc_body.isHidden():
            acc_button.setIcon(iconClosed)
        else:
            acc_button.setIcon(iconOpen)

    #creates a button (accordion header) and links it with given QWidget (accordion body), that gets hidden/shows when accordion header is clicked
    def create_accordion_widget(self, acc_title, acc_body_widget, hidden_at_start = False):
        vContainer = QVBoxLayout()
        vContainer.setAlignment(Qt.AlignLeft)
        acc_button = QPushButton(acc_title, objectName='accordionHeaderButton')

        acc_body_widget.setContentsMargins(50,0,0,0)
        acc_body_widget.setHidden(hidden_at_start)

        acc_button.clicked.connect(lambda: self.on_accordion_clicked(acc_body_widget, acc_button))
        self.on_accordion_clicked(acc_body_widget, acc_button)
        vContainer.addWidget(acc_button)
        vContainer.addWidget(acc_body_widget)

        return vContainer
        

def create_environment_parameter_widget():
    """ Factory function to create and return a ConfigWidget instance. """
    return EnvironmentParameterWidget()
