from PyQt5.QtCore import Qt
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
import numpy as np
import pandas as pd
import math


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


    def get_current_time(self) -> object:
        if hasattr(self, "current_time"):
            return self.current_time
        else:
            return 0


class FiringRateAnimation(QWidget):
    def __init__(self, data_path: str, data_file: str, pop_file: str, seed: int, max_sim_time: float, bin_size: float, plot_update_interval_in_ms: int, x_axis_interval_in_ms: int) -> None:
        super().__init__()
        
        self.data_folder_path = os.path.join(data_path, f"agent{seed}")
        self.data_filepath = os.path.join(self.data_folder_path, data_file)
        self.pop_filepath = os.path.join(self.data_folder_path, pop_file)
        self.plot_update_interval_in_ms = plot_update_interval_in_ms
        
        # delete files if they still exist, because they are from old simulation
        delete_file(self.pop_filepath)
        delete_file(self.data_filepath)
        
        self.max_sim_time = max_sim_time
        self.bin_size = bin_size
        self.x_axis_interval_in_ms = x_axis_interval_in_ms
        
        # Create the figure
        self.figure = Figure()
        self.canvas = FigureCanvas(self.figure)
        self.ax = self.figure.add_subplot(111)
        self.ax.set_ylabel('Neuron IDs')
        self.ax.set_xlabel('Time (ms)')
        
        # Create the Widget where the figure lays
        layout = QVBoxLayout()
        layout.addWidget(self.canvas)
        self.setLayout(layout)
        
        self.wait_for_file_time = 0.1 # time that process sleeps until it tries again if a file does not exist
        self.listening = False
        self.initialized_data_structure = False
        
        self.current_sim_time_generator = lambda: 0
        
        
    
    
    
    def initialize_data_structure(self):
        while True:
            try:
                pop_data = pd.read_csv(self.pop_filepath, sep='\t', index_col=False, header=0)
                break
            except FileNotFoundError:
                print(f"[WARNING] file \"{self.pop_filepath}\" does not exist (yet). Trying again in {self.wait_for_file_time} seconds.")
                time.sleep(self.wait_for_file_time)
                continue
                    
        self.neuron_id_offset = pop_data.id.min()
        self.neuron_ids = np.array(pop_data.id)
        
        time_vector = np.arange(start=0., stop=self.max_sim_time, step=self.bin_size)
        self.firing_rate_bins = np.zeros(shape=(pop_data.id.max() - pop_data.id.min() + 1, time_vector.size - 1), dtype=np.uint16)
        self.hist_edges = (time_vector[:-1] + time_vector[1:]) / 2

    
    
    def update_plot(self, frame):
        current_sim_time = self.current_sim_time_generator()
        # convert to ms
        current_sim_time_in_ms = current_sim_time * 1000
        
        # clear ax
        if hasattr(self, "colorbar"):
            self.colorbar.remove()

        if hasattr(self, "colorplot"):
            self.colorplot.remove()
        
        # calculate indices of bins to be plotted [a; b]
        b = current_sim_time_in_ms
        a = max(0, current_sim_time_in_ms - self.x_axis_interval_in_ms)
        b_idx = int(math.ceil(b / self.bin_size))
        a_idx = int(math.ceil(a / self.bin_size))
        
        self.ax.set_title(f"current time: {format(current_sim_time, '.2f')}")
        
        if a_idx == b_idx:
            return self.ax
        
        # print(f"hist: {self.hist_edges[a_idx:b_idx].shape}")
        # print(f"neuron_ids: {self.neuron_ids.shape}")
        # print(f"fr: {self.firing_rate_bins[:, a_idx:b_idx].shape}")
        
        self.colorplot = self.ax.pcolor(self.hist_edges[a_idx:b_idx], self.neuron_ids, self.firing_rate_bins[:, a_idx:b_idx] * 1000 / self.bin_size, edgecolors='none', vmin=0, vmax=700)
        
        self.colorbar = self.figure.colorbar(self.colorplot)
        self.ax.set_xlim([a_idx * self.bin_size, b_idx * self.bin_size])
        
        return self.ax
        
        
        
        
    def start_animation(self, current_sim_time_generator):
        self.current_sim_time_generator = current_sim_time_generator
        self.animation = FuncAnimation(self.figure, self.update_plot, interval=self.plot_update_interval_in_ms)


    def stop_animation(self):
        self.animation.event_source.stop()
        self.initialized_data_structure = False
        
    
    def start_listening(self):
        self.listening = True
        
        # create new thread that reads spikes from file in background
        self.file_observe_thread = threading.Thread(target=self.observe_file)
        self.file_observe_thread.daemon = True
        self.file_observe_thread.start()
        print(f"[INFO] observing file {self.data_filepath}")
        

    
    def stop_listening(self):
        self.listening = False
        self.file_observe_thread.join()
        self.file.close()
        print(f"[INFO] stopped observing file {self.data_filepath}")
        
        
    def observe_file(self):
        if not self.initialized_data_structure:
            self.initialize_data_structure()
        # open file
        while True:
            try:
                self.file = open(self.data_filepath, "r")
                break
            except(FileNotFoundError):
                print(f"[WARNING] file \"{self.data_filepath}\" does not exist (yet). Trying again in {self.wait_for_file_time} seconds.")
                time.sleep(self.wait_for_file_time)
                continue
        
        # read file
        self.observations = 0
        while True:
            if not self.listening:
                break
            
            # read next line in file
            line = self.file.readline() # example line: '266\t179.200\t'
            
            # split string into list
            entries = line.split("\t") # example entry: ['266', '179.200', '']
            
            if len(entries) >= 2:   # is not always two because there is an empty string element at index 2 sometimes
                # save data
                try:
                    neuron_id = int(entries[0])
                    neuron_id = neuron_id - self.neuron_id_offset
                    
                    t_spike = float(entries[1])
                    bin = int(math.floor(t_spike / self.bin_size))
                    
                    self.firing_rate_bins[neuron_id, bin] += 1
                    self.observations += 1
                except ValueError:
                    time.sleep(0.1)
            else:
                # reached EOF: wait until nest writes new data
                time.sleep(self.plot_update_interval_in_ms / 1000 / 2)
                continue
        

def delete_file(filepath):
    """Deletes file if it exists but does not throw an exception if it doesnt exist"""
    try:
        os.remove(filepath)
    except FileNotFoundError:
        pass