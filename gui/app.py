import sys
from PyQt5.QtWidgets import QApplication
from main_window import MainWindow



stylesheet = """
    QMainWindow {
        background-color: #ffffff
    }
    
    QPushButton {
        background-color: #4CAF50;
        border: 1px solid #b8b8b8;
        color: white;
        padding: 10px 20px;
        text-align: center;
        text-decoration: none;
        font-size: 16px;
        margin: 4px 2px;
        border-radius: 10px;
    }
    
    QTabWidget::pane {
        border: none;
        padding: 10px;
    }
    
    QTabWidget::tab-bar { 
        border: none;
    }
    
    QTabBar::tab {
        padding: 6px;
        margin: 2px;
        color: black;
        background-color: #efefef;
        border: 1px solid #b8b8b8;
        border-radius: 5;
        font-size: 16;
    }
                         
    QTabBar::tab:selected {
        padding: 6px;
        margin: 2px;
        color: white;
        background-color: #4CAF50;
        border: 1px solid #b8b8b8;
        border-radius: 5;
        font-size: 16;
    }
"""


if __name__ == '__main__':
    app = QApplication(sys.argv)
    app.setStyleSheet(stylesheet)
    window = MainWindow()
    sys.exit(app.exec_())
