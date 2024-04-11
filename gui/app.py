import sys
from PyQt5.QtWidgets import QApplication
from main_window import MainWindow
from stylesheet import stylesheet



if __name__ == '__main__':
    app = QApplication(sys.argv)
    app.setStyleSheet(stylesheet)
    window = MainWindow()
    sys.exit(app.exec_())
