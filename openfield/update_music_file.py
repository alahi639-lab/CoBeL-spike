"""

This Program helps to modify the parameters in the MUSIC file from the JSON file. 

**** How to use ****
1. Assign the JSON file name to the variable 'file_json'
2. Assign the MUSIC file name to the variable 'file_music'
3. To create a new MUSIC file with the updated parameters assign a new name with .music extension to the variable 'new_file_music'
   or to modify the old MUSIC file assign the old MUSIC file name (same as 'file_music' variable)
4. Use the functions from File_opration class to update specific paramaters in the MUSIC file from the JSON file
5. Now run this file to finally update the parameters in the MUSIC file.

**** File_operation class descrtiption ****
List of functions in the class to update the parameters with their description is below:
    update_simtime                     | updating the simulation time parameter
    update_simdt                       | updating the timestep parameter
    update_nest_number_of_processor    | updating the parameter for number of processor for nest
    update_input_num_neurons           | updating the number of neurons from input_params
    update_actor_num_neurons           | updating the number of neurons from actor_params

**Look at the Example section below for example of how to use the functions from File_operation class.
*Also note that in the JSON file, the time is in milisecond and in music it is in second.

"""
# Import the class
from update_classes import File_operation as f

###---  Input the file names here.  ---###

file_json='network_params.json'
file_music='nest_openfield.music'
new_file_music='new_sample_music.music'

###------------------------------------###

# Object of the File_operation
test1 = f(file_json,file_music)

###----- Example section**

# update the simulation time, simulation time step, number of processor used by nest, number of neurons from input and actor parms
test1.update_simtime()
test1.update_simdt()
test1.update_nest_number_of_processor()
test1.update_input_num_neurons()
test1.update_actor_num_neurons()

###-----

# Finally commite changes to the MUSIC file
test1.update_musicfile(new_file_music)

