from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from matplotlib.animation import FuncAnimation
from PyQt5.QtWidgets import QVBoxLayout, QWidget
import socket
import threading
import pickle
import os
import time
import select



class TrajectoryAnimation(QWidget):
    def __init__(self):
        super().__init__()

        # Create the figure
        self.figure = Figure()
        self.canvas = FigureCanvas(self.figure)
        self.ax = self.figure.add_subplot(111)
        
        # Create the Widget where the figure lays
        layout = QVBoxLayout()
        layout.addWidget(self.canvas)
        self.setLayout(layout)
        
        # Initialize variables for the animation
        self.x_data = []
        self.y_data = []
        self.trajectory, = self.ax.plot([], [], lw=2)
        self.start_position = self.ax.plot([], [], )
        self.animation = None
        self.frame = 0
        
        # Plot setup
        self.ax.set_xlim(-1.2, 1.2)
        self.ax.set_ylim(-1.2, 1.2)
        self.ax.set_aspect('equal', adjustable='box')
        
        # Container and variables for data received from simulation
        self.x_container = []
        self.y_container = []
        self.current_trial = 1
        self.prev_trial = 1
        self.current_time = 0.0
        
        # Create socket object
        self.host = socket.gethostname()
        self.port = 42069
        
        self.ports_opened = False
    
    
    def start_listening_to_port(self):
        # Start listening to port for data
        self.port_thread = threading.Thread(target=self.listen_to_port)
        self.port_thread.daemon = True
        self.port_thread.start()
        
    
    def stop_listening(self):
        self.listening = False
        self.close_server_socket()
        self.close_connections()
        self.port_thread.join()
    
    
    def connect(self):
        print("[INFO] Opening port")

        try:
            self.server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1) # Enable SO_REUSEADDR option
            self.server_socket.bind((self.host, self.port))
            self.server_socket.listen(1)  # Start listening for connections
            
            # Accept a connection
            self.c, _ = self.server_socket.accept()
            self.c.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)

            print("[INFO] Connection accepted")
            self.ports_opened = True  # Set flag to True when port is successfully opened
        except socket.error as e:
            print(f"[ERROR] Failed to open port: {e}")
            self.ports_opened = False
        except Exception as e:
            print(f"[ERROR] Unexpected error: {e}")
            self.ports_opened = False
    
    
    def close_server_socket(self):
        client_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        client_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        client_socket.settimeout(5)
        try:
            client_socket.connect((self.host, self.port))
        except socket.error as e:
            print(f"[CONNECTION NOT POSSIBLE] {e}")
            self.connected = False
        
        client_socket.shutdown(socket.SHUT_RDWR)
    
    
    def close_connections(self):
        print("[INFO] Connection closed")
        if self.ports_opened:
            self.c.close() # Close connection
            self.server_socket.close() # Close server socket
            self.ports_opened = False
    
    
    def listen_to_port(self):
        self.listening = True
        self.connect()
        
        while self.listening: 
            try:
                # If the socket is ready for reading, receive data
                data = self.c.recv(4096)
                
                # Deserialize data
                self.prev_trial = self.current_trial
                self.current_trial, self.current_time, x_pos, y_pos = list(pickle.loads(data))
                self.x_container.append(x_pos)
                self.y_container.append(y_pos)

                if self.prev_trial != self.current_trial:
                    self.x_data = []
                    self.y_data = []
            except Exception as e:
                # Handle other exceptions
                print(f"[ERROR] {e}")
                time.sleep(1.0)
                self.close_connections()
                self.connect()
        
        print("[INFO] Listening to port stopped")
        
        
    def start_animation(self):
        self.animation = FuncAnimation(self.figure, self.update_plot, interval=100)


    def stop_animation(self):
        self.animation.event_source.stop()
        self.animation = None
   
    
    def update_plot(self, frame):
        start_position = [0, 0]
        
        new_x = self.x_container
        self.x_container = []
        self.x_data.extend(new_x)
        
        new_y = self.y_container
        self.y_container = []
        self.y_data.extend(new_y)
        
        self.trajectory.set_data(self.x_data, self.y_data)
        self.ax.set_title(f"Time: {format(self.current_time, '.2f')}\nTrial: {self.current_trial}")
        
        return self.trajectory
        