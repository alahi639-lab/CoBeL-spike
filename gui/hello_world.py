import sys
from PyQt5.QtWidgets import QApplication, QLabel, QWidget


def main():
    app = QApplication(sys.argv)  # Create an instance of QApplication

    window = QWidget()  # Create a window
    window.setWindowTitle('PyQt Hello World Hannes')  # Set the window title
    window.setGeometry(100, 100, 1800, 800)  # Set window size and position

    # Create a label with text
    label = QLabel('<h2>Hello, World by Hannes!</h2>', parent=window)
    label.move(60, 15)  # Position the label inside the window

    window.show()  # Display the window

    sys.exit(app.exec_())  # Start the application's main loop


if __name__ == '__main__':
    main()
