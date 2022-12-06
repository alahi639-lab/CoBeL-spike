"""

This file helps in updating the MUSIC file or create a new MUSIC file from the JSON file.
It creates a dictionary from the JSON file and a list from the MUSIC file. Then it compares the corrosponding parameters 
and updates the list. Then the list is printed as a new MUSIC file or it is updated to the old MUSIC file.

"""

import json
import numpy as np
import re
from colorama import Fore, Style


# Check_content class checks each corrosponding items from the JSON (dictionary) and music (list) file
class Check_content:

    # Returns the string before equal(=) sign
    def only_string(self, string):
        only_str = ''
        for s in string:
            if (s == '='):
                break
            only_str = only_str + s
        return only_str

    # Returns the number after eqial(=) sign as a string
    def only_number(self, string):
        only_num = ''
        temp = 0
        for s in string:
            if (temp == 1):
                if (s == '/n'):
                    break
                only_num = only_num + s
            if (s == '='):
                temp = 1
        return only_num

    # Returns the number within sqarebrackets([]) as a string
    def between_brackets(self, string):
        phrase = ''
        temp = 0
        for s in string:
            if (temp == 1):
                if (s == ']'):
                    break
                phrase = phrase + s
            if (s == '['):
                temp = 1
        return phrase

    def check_port(self, data_json, data_music, port):
        len = np.size(data_music)
        incr = 0
        for i in range(len):
            unstripped = self.only_string(data_music[i])
            string = self.only_string(data_music[i]).strip()
            # Check port
            if (string == 'zmq_addr'):
                old_address = data_music[i].split('=')[1]
                splt = old_address.rsplit(':', 1)
                base = splt[0]
                cport = port + incr
                new_address = base + ':' + str(cport)
                data_music[i] = unstripped + '=' + new_address + '\n'
                incr += 1
        return (data_music)

    # Checks and update,if requires, the simulation time parameter from JSON dictionary to MUSIC list
    def check_simtime(self, data_json, data_music):
        len = np.size(data_music)
        simulation_time = (data_json['simtime']) / 1000
        for i in range(len):
            string = self.only_string(data_music[i])
            ##Check stop time
            if (string == 'stoptime'):
                stoptime_m = self.only_number(data_music[i])
                if (float(stoptime_m) != simulation_time):
                    data_music[i] = string + '=' + str(simulation_time) + '\n'
                    break
        return (data_music)

    # Checks and update,if requires, the timestep parameter from JSON dictionary to MUSIC list
    def check_dt(self, data_json, data_music):
        len = np.size(data_music)
        simulation_timestep = (data_json['dt']) / 1000
        for i in range(len):
            string = self.only_string(data_music[i])
            ##Check stop time
            if (string == 'music_timestep'):
                stoptime_m = self.only_number(data_music[i])
                if (float(stoptime_m) != simulation_timestep):
                    data_music[i] = string + '=' + str(simulation_timestep) + '\n'
                    break
        return (data_music)

    # Checks and update,if requires, the parameter for number of processor for nest from JSON dictionary to MUSIC list
    def check_nest_numberOfprocessor(self, data_json, data_music):
        len = np.size(data_music)
        temp = 0
        simulation_np_nest = (data_json['np_nest'])
        for i in range(len):
            header = self.between_brackets(data_music[i])
            if (header == 'nest'):
                temp = 1
            if (temp == 1):
                string = self.only_string(data_music[i])
                if (string == '  np'):
                    number_of_processor_m = self.only_number(data_music[i])
                    temp = 0
                    if (int(number_of_processor_m) != simulation_np_nest):
                        data_music[i] = string + '=' + str(simulation_np_nest) + '\n'
                        break
        return (data_music)

    # Checks and update,if requires, the number of neurons from input_params of JSON dictionary to MUSIC list
    def check_input_num_neurons(self, data_json, data_music):
        len_music_data = np.size(data_music)

        # data about the total number of the cells 
        n_place_cells = data_json['place']['num_neurons']
        n_grid_cells = data_json['grid']['num_neurons']
        n_border_cells= data_json['border']['num_neurons']
        
        simulation_inp_params_num_neurons = n_place_cells + n_grid_cells + n_border_cells
        
        # The lines that are added to the music file
        data_line="discretize_p.out->nest.p_in_"
        place_cells = f"{data_line}p[{n_place_cells}]\n"
        grid_cells = f"{data_line}g[{n_grid_cells}]\n"
        border_cells = f"{data_line}b[{n_border_cells}]\n"

        cell_data = zip(['p', 'g', 'b'], [place_cells, grid_cells, border_cells], [n_place_cells, n_grid_cells, n_border_cells])

        for cell_type, cell_line, n_cells in cell_data:
            data_block_start = f"[discretize_{cell_type}]\n"
            
            # determine the index of the line containing data for this cell type
            line_index = [data_music.index(l) for l in data_music if l.find(f"{data_line}{cell_type}") != -1]
            # if the line cannot be found then add it to the end
            if len(line_index) == 0 and n_cells > 0:
                data_music.append(cell_line)
            # if there are 0 cells of a cell type then remove the last line containing the amount of these cells
            # and remove the field containg all the data about these cells
            elif len(line_index) > 0 and n_cells == 0:
                data_music.remove(line_index[0])
                # remove the other data by determining the the index of the data block
                # then remove the next 6 lines, wich is typically the length of the block
                if data_block_start in data_music:
                    data_block_index = data_music.index(data_block_start)
                    del a[data_block_index: data_block_index + 7]

            # else fill in the correct amount of cells for that line
            elif len(line_index) > 0 and n_cells > 0:
                data_music[line_index[0]] = cell_line
            
               
        #        simulation_place_spacial_prop_nrows=data_json['place']['spatial_prop']['nrows']
        #        simulation_place_spacial_prop_ncols=data_json['place']['spatial_prop']['ncols']
        #        simulation_inp_params_num_neurons= simulation_place_spacial_prop_nrows*simulation_place_spacial_prop_ncols
        
        for i in range(len_music_data):
            location = data_music[i].find('nest.p_in[')
            if (location != -1):
                input_num_neurons_m = self.between_brackets(data_music[i][location:])
                if ((input_num_neurons_m.isnumeric()) == False):
                    raise TypeError("Number of input neurons in MUSIC file is not proper..")
                data_music[i] = data_music[i][0:(location)] + 'nest.p_in[' + str(simulation_inp_params_num_neurons) + ']\n'
        
        len_music_data = np.size(data_music)

        for i in range(len_music_data):
            location = data_music[i].find('nest.p_in[')
            if (location != -1):
                input_num_neurons_m = self.between_brackets(data_music[i][location:])
                if ((input_num_neurons_m.isnumeric()) == False):
                    raise TypeError("Number of input neurons in MUSIC file is not proper..")
                data_music[i] = data_music[i][0:(location)] + 'nest.p_in[' + str(
                    simulation_inp_params_num_neurons) + ']\n'
                break
        return (data_music)

    # Checks and update,if requires, the number of neurons from actor_params of JSON dictionary to MUSIC list
    def check_actor_num_neurons(self, data_json, data_music):
        len = np.size(data_music)
        simulation_actor_params_num_neurons = data_json['action']['num_neurons']
        for i in range(len):
            location = data_music[i].find('vecsum.in[')
            if (location != -1):
                input_num_neurons_m = self.between_brackets(data_music[i][location:])
                if ((input_num_neurons_m.isnumeric()) == False):
                    raise TypeError("Number of actor neurons in MUSIC file is not proper..")
                data_music[i] = data_music[i][0:(location)] + 'vecsum.in[' + str(
                    simulation_actor_params_num_neurons) + ']\n'
                break
        return (data_music)

    def check_representation_type(self, data_json, data_music):
        len = np.size(data_music)
        temp = 0
        simulation_representation_type = data_json['place']['representation_type']
        for i in range(len):
            header = self.between_brackets(data_music[i])
            if (header == 'discretize'):
                temp = 1
            if (temp == 1):
                location = data_music[i].find('  representation_type=')
                if (location != -1):
                    data_music[i] = data_music[i][
                                    0:(location)] + '  representation_type=' + simulation_representation_type + '\n'
                    break
        return (data_music)


# File_operation opens, updates and closes the actual JSON and MUSIC file and convert it into python readable format
class File_operation(Check_content):
    data_json = None
    data_music = None
    data_music_old = None

    # Constructor that loads the files and convert it into python readable format for later use
    def __init__(self, file_json, file_music):
        try:
            f = open(file_json)
            print('JSON file loaded...')
        except FileNotFoundError:
            print(
                'JSON file not found. Please check the directory provided is right or if the file is in same folder as this python code')
        except:
            print('Other error regarding the JSON file')
        self.data_json = json.load(f)
        f.close()
        try:
            g = open(file_music)
            print('MUSIC file read...')
        except FileNotFoundError:
            print(
                'MUSIC file not found. Please check the directory provided is right or if the file is in same folder as this python code')
        except:
            print('Other error regarding the JSON file')
        self.data_music = g.readlines()
        g.close()
        try:
            g = open(file_music)
        except FileNotFoundError:
            print(
                'MUSIC file not found. Please check the directory provided is right or if the file is in same folder as this python code')
        except:
            print('Other error regarding the JSON file')
        self.data_music_old = g.readlines()
        g.close()

    # Updates/create a new MUSIC file after the required changes from the JSON file
    def update_musicfile(self, new_file_music):
        try:
            g = open(new_file_music, 'w+')
            for item in self.data_music:
                g.write(item)
            g.close()
            print('MUSIC file udpadated/created from the JSON file...')
        except:
            print('Error is creating/updating MUSIC file')

    # This segment calls the functions of the inherited class Check_content to update the list created from the MUSIC file

    def update_simtime(self):
        self.data_music = Check_content().check_simtime(self.data_json, self.data_music)

    def update_port(self, port):
        self.data_music = Check_content().check_port(self.data_json, self.data_music, port)

    def update_simdt(self):
        self.data_music = Check_content().check_dt(self.data_json, self.data_music)

    def update_nest_number_of_processor(self):
        self.data_music = Check_content().check_nest_numberOfprocessor(self.data_json, self.data_music)

    def update_input_num_neurons(self):
        self.data_json['grid']['num_neurons'] = np.dot(self.data_json['grid']['cells_prop']['g_nrows'], self.data_json['grid']['cells_prop']['g_ncols'])
        self.data_json['place']['num_neurons'] = self.data_json['place']['cells_prop']['p_nrows'] * self.data_json['place']['cells_prop']['p_ncols']
        self.data_json['border']['num_neurons'] = 8 if self.data_json['border']['cells_prop']['flag'] else 0
        self.data_music = Check_content().check_input_num_neurons(self.data_json, self.data_music)

    def update_actor_num_neurons(self):
        self.data_music = Check_content().check_actor_num_neurons(self.data_json, self.data_music)

    def update_representation_type(self):
        self.data_music = Check_content().check_representation_type(self.data_json, self.data_music)

    ###-----

    # Prints the changes in parameters and return number of changes
    def print_changes(self):
        counter = 0
        for i in range(np.size(self.data_music)):
            if (self.data_music_old[i] != self.data_music[i]):
                if (counter == 0):
                    print(
                        "The following paratemetrs are updated to the new MUSIC file (new in green and old value in red) from the JSON file:")
                counter += 1
                print(Fore.RED + self.data_music_old[i])
                print(Fore.GREEN + self.data_music[i])
        print(Style.RESET_ALL)
        return counter
