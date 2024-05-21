import json

def getAllEnvParameters():

    with open("openfield/original_params/original_env_params.json") as json_file:
        env_params_dict = json.load(json_file)

    return env_params_dict

def getEnvParameter(param):
    for key, value in recursive_items(getAllEnvParameters()):
        if param == key:
            return value
        
    return "not_found"

def getAllNetworkParameters():

    with open("openfield/original_params/original_network_params_spikingnet.json") as json_file:
        env_params_dict = json.load(json_file)

    return env_params_dict

def getNetworkParameter(param):
    for key, value in recursive_items(getAllNetworkParameters()):
        if param == key:
            return value
        
    return "not_found"

def getAllSimParameters():

    with open("openfield/original_params/original_sim_params.json") as json_file:
        env_params_dict = json.load(json_file)

    return env_params_dict

def getSimParameter(param):
    for key, value in recursive_items(getAllSimParameters()):
        if param == key:
            return value
        
    return "not_found"

def recursive_items(dictionary):
    for key, value in dictionary.items():
        if type(value) is dict:
            yield from recursive_items(value)
        else:
            yield (key, value)