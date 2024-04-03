import numpy as np
import json
import os
import re
from itertools import product

max_num_trs = 30

seed_start = 0
max_value = 50



learning_rates = [
0.01,0.4,0.6,
#    0.02, 0.05, 0.1, 
#    0.15, 0.2, 
   0.1, 0.3
    ]

learning_rate_list = [(lr, lr) for lr in learning_rates] + [(lr, -lr) for lr in learning_rates]
def make_seed_list(start, m, max_value):
    seed_list = []
    current_value = start

    while current_value <= max_value:
        seed_list.append(current_value)
        current_value += m

    return seed_list

purt_cons = 200
pwd = os.getcwd()

for i in range(5):
    i = i + 1

    if "sim_" + str(i) in pwd:
        seed_list = make_seed_list(seed_start + i,4, max_value) 
        purt_cons = i * 100
        break
    else:
        seed_list = [i for i in range(1, 6)]
        purt_cons = i * 100

noise_weight = +30.0
noise_fr = 2000.0
noise_std = 5.0
Wmax = 40.0


pert_dict = {
    'sigma_pc': [0.2],
    'ncol_pc': [21],
    'learning_rate': learning_rate_list,
    'goal_rad': [[0.2]],
    'start_x': [0.0],
    'start_y': [0.0],
    'max_tr_dur': [5000],
    'goal_xy': [[0.5, -0.5, 0.5],[0.5]],
    'seed' : seed_list
}

# Get all combinations for all keys, treating 'goal_xy' as a single list
combinations = list(product(*pert_dict.values()))

# Create a list of dictionaries with keys and corresponding values
combination_dicts = [dict(zip(pert_dict.keys(), combo)) for combo in combinations]









def fr_place(fr, sig, row_num, width):
    x = np.linspace(-width / 2, width / 2, row_num)
    col_num = row_num
    y = np.linspace(-width / 2, width / 2, col_num)
    mid = [x[int(len(x) / 2)], y[int(len(y) / 2)]]
    max_fr = 0
    for x_ in x:
        for y_ in y:
            i = ((x_ - mid[0]) / sig) ** 2
            j = ((y_ - mid[1]) / sig) ** 2
            max_fr += np.exp(-(i + j) / 2) * fr
    return max_fr


def find_fr(max_val, sig, num, width):
    fr = 1
    while fr_place(fr, sig, num, width) <= max_val:
        fr = fr + 1
    return fr

def create_list(first_set, second_set):
    x_reward = [0.5] * first_set + [-0.5] * second_set
    y_reward = [0.5] * first_set + [-0.5] * second_set
    return x_reward,y_reward



def nom_update(nom_line, adr_pert_val):
    crnt_val = int(re.findall(r"\d+", nom_line)[0])
    return nom_line.replace(str(crnt_val), str(int(crnt_val) + adr_pert_val))




# if scale_sigma and scale_cell_num:
#     m_list.append(1.0)
#     m_list.sort()

print("!")
print(seed_list)
if seed_list[0] % 2 == 1:
    combination_dicts.reverse()



path = './original_params/'



for i,combination in enumerate(combination_dicts):
        sigma_pc = combination["sigma_pc"]
        ncol_pc = combination["ncol_pc"]
        (A_plus,A_minus) = combination["learning_rate"]
        goal_rad = combination["goal_rad"]
        start_x = combination["start_x"]
        start_y = combination["start_y"]
        max_tr_dur = combination['max_tr_dur']
        goal_xy = combination["goal_xy"]
        seed = combination['seed']
        
        max_fr = find_fr(3490, sigma_pc, ncol_pc, 2.4)


        with open(path + 'original_network_params_spikingnet.json', 'r') as fl:
            nwps = json.load(fl)

        with open(path + 'original_sim_params.json', 'r') as fl:
            spr = json.load(fl)

        with open(path + 'original_nest_openfield.music', 'r') as fl:
            nom = fl.readlines()

        with open(path + 'original_env_params.json', 'r') as fl:
            opf = json.load(fl)

        nwps['place']['cells_prop']['max_fr'] = max_fr
        nwps['place']['cells_prop']['p_row_sigma'] = sigma_pc
        nwps['place']['cells_prop']['p_col_sigma'] = sigma_pc

        nwps['place']['cells_prop']['p_ncols'] = ncol_pc
        nwps['place']['cells_prop']['p_nrows'] = ncol_pc
        nwps['place']['num_neurons'] = ncol_pc ** 2
        
        nwps['place']['syn_params']['Wmax'] = Wmax
        
#        nwps['border']['cells_prop']['max_fr'] = 500.0
        
        nom[11] = nom_update(nom[11], purt_cons)
        nom[43] = nom_update(nom[43], purt_cons)
        nom[51] = nom_update(nom[51], purt_cons)
        nom[58] = 'discretize_p.out->nest.p_in_p[{}]\n'.format(ncol_pc ** 2)

        opf['RewardSender']['socket'] = opf['RewardSender']['socket'] + purt_cons
        opf['CommandReceiver']['socket'] = opf['CommandReceiver']['socket'] + purt_cons
        opf['ObservationSender']['socket'] = opf['ObservationSender']['socket'] + purt_cons

        
        goalstr = "g"+str(combination["goal_xy"]).replace('[', '').replace(']', '').replace(',', '-').replace(' ', '')
        data_path =  ('../data/' 
        + goalstr+"_"
        +str(int(noise_weight))+"_"
        +str(int(noise_fr))+"_"
        + str(A_plus)+"-"+str(A_minus)+"_"
        +str(sigma_pc)+"_"
        +'/agent{}'.format(seed))
        
        nwps['noise']['num_neurons'] = 40
        nwps['noise']['trg_conn']['syn_spec']['weight'] = noise_weight
        nwps['noise']['cells_prop']['max_fr'] = noise_fr
        nwps['noise']['trg_conn_rnd']['std']  = noise_std
        nwps['dopamine_n']['num_neurons'] = 1

        nwps['place']['syn_params']['A_plus'] = A_plus
        nwps['place']['syn_params']['A_minus'] = A_minus        

        spr['data_path'] = data_path
        spr['trial_params']['goal_size1'] = goal_rad
        spr['trial_params']['goal_size2'] = goal_rad
        spr['trial_params']['goal_x'] = goal_xy
        spr['trial_params']['goal_y'] = goal_xy


        spr['max_num_trs'] = max_num_trs
        spr['simtime'] = spr['max_num_trs'] * spr['trial_params']["max_tr_dur"][0] + 1000
        
        spr['goal_xy'] = goalstr


        with open('network_params_spikingnet.json', 'w') as fl:
            json.dump(nwps, fl, indent=2)
        with open('sim_params.json', 'w') as fl:
            json.dump(spr, fl, indent=2)
        with open('env_params.json', 'w') as fl:
            json.dump(opf, fl, indent=2)
        with open('nest_openfield.music', 'w') as f:
            for item in nom:
                f.write("%s" % item)

        seed = str(seed)
        if os.path.isfile(data_path.replace("agent","fig-")+"/behavior_performance.pdf"):
            print(data_path+"--->exists")
        else:
            print("....................................")
            print("simulation:")
            print("seed =",seed)
            print("max_fr =",max_fr)
            print("PC_N =",ncol_pc)
            print('sig =',sigma_pc)
            print("seed =", seed)
            print("A_plus =", A_plus)
            print("A_minus =", A_minus)
            print("goal_xy =", goal_xy)
            print("....................................")
            os.system('nice -n 18 ./run_sim_openfield_recursive.sh '+seed+' '+seed)
