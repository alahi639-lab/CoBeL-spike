import json

def getEnvParameters():

    with open("openfield/original_params/original_env_params.json") as json_file:
        env_params_dict = json.load(json_file)

    return env_params_dict

def getNetworkParameters():

    with open("openfield/original_params/original_network_params_spikingnet.json") as json_file:
        env_params_dict = json.load(json_file)

    return env_params_dict

def getSimParameters():

    with open("openfield/original_params/original_sim_params.json") as json_file:
        env_params_dict = json.load(json_file)

    return env_params_dict

def setEnvParameters(param_dict):

    with open("openfield/original_params/original_env_params.json", "w") as outfile: 
        json.dump(param_dict, outfile)

