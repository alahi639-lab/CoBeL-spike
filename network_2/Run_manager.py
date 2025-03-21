import json
import subprocess
import os
from itertools import product

def set_nested_value(data, keys, value):
    """
    Sets a value in a nested dictionary given a list of keys.

    Parameters:
        data (dict): The dictionary to modify.
        keys (list): List of keys defining the nested path.
        value: The value to set at the specified path.
    """
    for key in keys[:-1]:
        data = data[key]
    data[keys[-1]] = value

def run_simulations(array_values,array_permutation_flag, array_keys, seeds, config_file_in='network_params_spikingnet_separated.json', run_script='./run_sim.sh'):
    """
    Modifies the configuration file and runs the simulation for each combination of parameters and seeds.

    Parameters:
        array_values (dict): Dictionary where keys are variable names and values are lists of possible values.
        array_keys (list): List of nested keys corresponding to the parameters in array_values.
        seeds (list): List of seeds to use in the simulations.
        config_file (str): Path to the configuration JSON file.
        run_script (str): Path to the simulation script.

    """
    
    config_file = os.path.join("original_params",config_file_in)
    # Ensure the configuration file exists
    if not os.path.isfile(config_file):
        raise FileNotFoundError(f"Configuration file {config_file} not found.")

    # Ensure the simulation script exists
    if not os.path.isfile(run_script):
        raise FileNotFoundError(f"Simulation script {run_script} not found.")

    # Generate all combinations of parameters
    parameter_names = list(array_values.keys())
    combinations = generate_combinations(array_values, array_permutation_flag)

    for k , combination in enumerate(combinations):
        # Load the configuration file
        with open(config_file, 'r') as file:
            config = json.load(file)

        # Update the configuration with the current combination of parameters
        for i, param in enumerate(parameter_names):
            nested_keys = array_keys[i]  # Get the corresponding nested keys
            set_nested_value(config, nested_keys, combination[i])

        # Save the modified configuration back to the new file
        
        with open(config_file_in, 'w') as file:
            json.dump(config, file, indent=4)

        # Run the simulation for each seed
        
        print(f"Running simulation with parameters: {combination} and seed: {seeds[k]}")
        result = subprocess.run([run_script, str(seeds[k]), str(seeds[k])], capture_output=True, text=True)

        if result.returncode != 0:
            print(f"Error running simulation with seed {seeds[k]}: {result.stderr}")
        else:
            print(f"Simulation completed with seed {seeds[k]}: {result.stdout}")

# Example usage

# Revalution of [1002,802+, 1403, 1403+]
'''
array_values = {
    "wee": [9.85,9.852, 9.87,9.87, 9.88],
    "ree": [0.41,0.41,0.41,0.41,0.41],
    "wie" : [10.6,10.6,10.6,10.6,10.6],
    "rie" :[0.41,0.41,0.41,0.41,0.41],
    "wei" : [-52.0,-52.0,-51.0,-51.0,-51.5],
    "rei": [0.39,0.39,0.39,0.39,0.39],
    "wii" : [-49.0,-49.0,-49.0,-49.0,-49.0],
    "rii" : [0.39,0.39,0.39,0.39,0.39],
    "external_rate_E" : [3055,3060.0,3055.0,3060.0,3055.0],
    "external_rate_I" : [3035,3035.0,3045.0,3045.0,3045.0]
}
array_values = {
    "wee": [9.84,9.855, 9.872,9.875, 9.88],
    "ree": [0.41,0.41,0.41,0.41,0.41],
    "wie" : [10.6,10.6,10.6,10.6,10.6],
    "rie" :[0.41,0.41,0.41,0.41,0.41],
    "wei" : [-50.0,-52.0,-51.0,-51.0,-51.5],
    "rei": [0.39,0.39,0.39,0.39,0.39],
    "wii" : [-49.0,-49.0,-49.0,-49.0,-49.0],
    "rii" : [0.39,0.39,0.39,0.39,0.39],
    "external_rate_E" : [3060,3055.0,3055.0,3060.0,3055.0],
    "external_rate_I" : [3035,3035.0,3045.0,3045.0,3045.0]
}



array_values = {
    "wee": [9.75,9.75,9.75 , 9.75 , 10.0],
    "wie" : [12.5,12.5,13.5 ,12.5 ,12.5],
    "wei" : [-55.0,-55.0,-55.0 , -65.0 , -55.0],
    "wii" : [-45.0,-45.0,-45.0, -45.0 , -45.0],
    "w_scale":[1.8,2.0,2.0,2.0,1.8],
    "r_scale" : [0.35,0.35,0.35,0.35,0.35],
    "EXC_external_rate_to_E" : [1500.0,1450.0,1600.0,1600.0,1400.0],
    "EXC_external_rate_to_I" : [1500.0,1450.0,1600.0,1600.0,1400.0],
    "INH_external_rate_to_E" : [1.5 * x for x in [1500.0,1450.0,1600.0,1600.0,1400.0]],
    "INH_external_rate_to_I" : [1.5 * x for x in [1500.0,1450.0,1600.0,1600.0,1400.0]],
    "external_rate_E_rest" : [1500.0,1450.0,1600.0,1600.0,1400.0],
    "external_rate_I_rest" : [0.95 * x for x in [1500.0,1450.0,1600.0,1600.0,1400.0]],
    "INH_external_rate_to_E_rest" : [1.5 * x for x in [1500.0,1450.0,1600.0,1600.0,1400.0]],
    "INH_external_rate_to_I_rest" :[0.95 * 1.5 * x for x in [1500.0,1450.0,1600.0,1600.0,1400.0]]
}


array_values = {
    "wee": [9.75,9.85,9.75,9.75,10.0],
    "wie" : [12.5,12.5,13.5,12.5 ,12.5],
    "wei" : [-55.0,-55.0,-55.0,-60.0,-55.0],
    "wii" : [-45.0,-45.0,-45.0,-45.0,-45.0],
    "w_scale":[1.9,2.1,2.2,2.0,1.8],
    "r_scale" : [0.35,0.35,0.35,0.35,0.35],
    "EXC_external_rate_to_E" : [1530.0,1490.0,1570.0,1570.0,1460.0],
    "EXC_external_rate_to_I" : [1530.0,1490.0,1570.0,1570.0,1460.0],
    "INH_external_rate_to_E" : [1.5 * x for x in [1530.0,1490.0,1570.0,1570.0,1460.0]],
    "INH_external_rate_to_I" : [1.5 * x for x in [1530.0,1490.0,1570.0,1570.0,1460.0]],
    "external_rate_E_rest" : [1530.0,1490.0,1570.0,1570.0,1460.0],
    "external_rate_I_rest" : [0.95 * x for x in [1530.0,1490.0,1570.0,1570.0,1460.0]],
    "INH_external_rate_to_E_rest" : [1.5 * x for x in [1530.0,1490.0,1570.0,1570.0,1460.0]],
    "INH_external_rate_to_I_rest" :[0.95 * 1.5 * x for x in [1530.0,1490.0,1570.0,1570.0,1460.0]]
}

array_values = {
    "wee": [9.80,9.85,9.75,9.77,10.0],
    "wie" : [12.5,12.5,13.0,12.5 ,12.5],
    "wei" : [-55.0,-55.0,-55.0,-57.0,-55.0],
    "wii" : [-45.0,-45.0,-45.0,-45.0,-45.0],
    "w_scale":[2.0,2.1,2.2,2.0,2.0],
    "r_scale" : [0.35,0.35,0.35,0.35,0.35],
    "EXC_external_rate_to_E" : [1500.0,1470.0,1550.0,1550.0,1480.0],
    "EXC_external_rate_to_I" : [1500.0,1470.0,1550.0,1550.0,1480.0],
    "INH_external_rate_to_E" : [1.5 * x for x in [1500.0,1470.0,1550.0,1550.0,1480.0]],
    "INH_external_rate_to_I" : [1.5 * x for x in [1500.0,1470.0,1550.0,1550.0,1480.0]],
    "external_rate_E_rest" : [1500.0,1470.0,1550.0,1550.0,1480.0],
    "external_rate_I_rest" : [0.95 * x for x in [1500.0,1470.0,1550.0,1550.0,1480.0]],
    "INH_external_rate_to_E_rest" : [1.5 * x for x in [1500.0,1470.0,1550.0,1550.0,1480.0]],
    "INH_external_rate_to_I_rest" :[0.95 * 1.5 * x for x in [1500.0,1470.0,1550.0,1550.0,1480.0]]
}
'''
array_values = {
    "wee": [9.80,9.83,9.75,9.78,9.95],
    "wie" : [12.5,13.0,13.0,12.2 ,12.5],
    "wei" : [-58.0,-58.0,-56.0,-56.0,-60.0],
    "wii" : [-45.0,-45.0,-45.0,-45.0,-45.0],
    "w_scale":[2.0,2.1,2.05,2.0,2.0],
    "r_scale" : [0.35,0.35,0.35,0.35,0.35],
    "EXC_external_rate_to_E" : [1510.0,1470.0,1530.0,1520.0,1480.0],
    "EXC_external_rate_to_I" : [1510.0,1470.0,1530.0,1520.0,1480.0],
    "INH_external_rate_to_E" : [1.5 * x for x in [1510.0,1470.0,1530.0,1520.0,1480.0]],
    "INH_external_rate_to_I" : [1.5 * x for x in [1510.0,1470.0,1530.0,1520.0,1480.0]],
    "external_rate_E_rest" : [1510.0,1470.0,1530.0,1520.0,1470.0],
    "external_rate_I_rest" : [0.95 * x for x in [1510.0,1470.0,1530.0,1520.0,1480.0]],
    "INH_external_rate_to_E_rest" : [1.5 * x for x in [1510.0,1470.0,1530.0,1520.0,1480.0]],
    "INH_external_rate_to_I_rest" :[0.95 * 1.5 * x for x in [1510.0,1470.0,1530.0,1520.0,1480.0]]
}






array_permutation_flag = [False,False,False,False,False,False,False,False,False,False,False,False,False,False]
array_keys = [
    ["layer2", "conn_dict_EE", "weights", "mean"],
    ["layer2", "conn_dict_IE", "weights", "mean"],
    ["layer2_inh", "conn_dict_EI", "weights", "mean"],
    ["layer2_inh", "conn_dict_II", "weights", "mean"],
    ["layer2", "conn_dict_EE", "weight_Coef"],
    ["layer2", "conn_dict_EE", "radii_Coef"],
    ["layer2","ext_inputs" , "model_params","rate_explore"],
    ["layer2_inh","ext_inputs" , "model_params","rate_explore"],
    ["layer2","ext_inputs" , "model_params","rate_inh_explore"],
    ["layer2_inh","ext_inputs" , "model_params","rate_inh_explore"],
    ["layer2","ext_inputs" , "model_params","rate_rest"],
    ["layer2_inh","ext_inputs" , "model_params","rate_rest"],
    ["layer2","ext_inputs" , "model_params","rate_inh_rest"],
    ["layer2_inh","ext_inputs" , "model_params","rate_inh_rest"]
]

# Generate combinations based on permutation flags
# Generate combinations based on permutation flags
def generate_combinations(array_values, permutation_flags):
    permuted_values = []
    fixed_values = []

    for key, flag in zip(array_values.values(), permutation_flags):
        if flag:
            permuted_values.append(key)
        else:
            fixed_values.append(key)

    if not permuted_values:
        return list(zip(*array_values.values()))  # No permutations needed

    permuted_combinations = list(product(*permuted_values))
    fixed_combinations = list(zip(*fixed_values))

    # Combine permuted combinations with fixed combinations
    result = []
    for permuted in permuted_combinations:
        for fixed in fixed_combinations:
            combined = []
            permuted_index = 0
            fixed_index = 0
            for flag in permutation_flags:
                if flag:
                    combined.append(permuted[permuted_index])
                    permuted_index += 1
                else:
                    combined.append(fixed[fixed_index])
                    fixed_index += 1
            result.append(combined)

    return result

combinations = generate_combinations(array_values, array_permutation_flag)
# Generate combinations
#combinations = list(product(*array_values.values()))
print("combinations",combinations)
# Generate seeds starting from 200
seeds = list(range(180, 180 + len(combinations)))
print("seeds",seeds)
run_simulations(array_values,array_permutation_flag, array_keys, seeds)
