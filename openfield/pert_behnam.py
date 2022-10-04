import numpy as np
import json
import os
from datetime import date
import shutil 
import sys
import numpy as np
import itertools
import re



scale_sigma = False
scale_cell_num = True
seed_start = 0

defult_sig = 0.2
defult_PC = 21

def make_seed_list(successive,start,number):
    seed_list = []
    n = 0
    while n < number:
        item = start+successive*n
        seed_list.append(item)
        n += 1
    return seed_list



seed_list = [1.]
purt_cons = 200
pwd = os.getcwd()
pwd = 'sim_3'
for i in range(5):
    i = i+1
    if "sim_"+str(i) in pwd:
        seed_list = make_seed_list(5,seed_start+i,20)# make_seed_list(successive,start,number)
        purt_cons = i*100



if not scale_sigma and scale_cell_num:
    study_type = 'sig-cons_n-change'
elif scale_sigma and not scale_cell_num:
    study_type = 'sig-changes_n-cons'
elif scale_sigma and scale_cell_num:
    study_type = 'sig-change_n-change'
else:
    print("both 'scale_sigma' and 'scale_cell_num' are constant!!!")


def fr_place(fr, sig, row_num, width):
    x = np.linspace(-width/2, width/2, row_num)
    col_num = row_num
    y = np.linspace(-width/2, width/2, col_num)
    mid = [x[int(len(x)/2)],y[int(len(y)/2)]]
    max_fr = 0
    for x_ in x:
        for y_ in y:
            i = ((x_-mid[0])/sig)**2
            j = ((y_-mid[1])/sig)**2
            max_fr += np.exp(-(i+j)/2)*fr
    return max_fr




def find_fr(max_val,sig, num,width):
    fr = 1
    while fr_place(fr, sig, num, width) <= max_val:
        fr = fr+1
    return fr
  
m_list = [1.]


def nom_update(nom_line, adr_pert_val):
    crnt_val = int(re.findall(r"\d+", nom_line)[0])
    return nom_line.replace(str(crnt_val), str(int(crnt_val)+adr_pert_val))


# if scale_sigma and scale_cell_num:
#     m_list.append(1.0)
#     m_list.sort()

print("!")
print(seed_list)
if seed_list[0]%2 ==1:
    m_list.reverse()

path = './'

for seed in seed_list:
    for m in m_list:
       
        
        if scale_sigma:
            sig = np.round(defult_sig/m,2)
        else:
            sig = defult_sig
            
        if scale_cell_num:
            PC_N = m*defult_PC
            PC_N = np.round(PC_N)
            PC_N = int(PC_N)
        else:
            PC_N = defult_PC

        max_fr = find_fr(3490,sig,PC_N,2.4)

        print("seed=",seed)
        print("m=",m)
        print("max_fr=",max_fr)
        print("PC_N=",PC_N)
        print('sig=',sig)
        print("....................................")

        
        with open(path+'original_network_params_spikingnet.json', 'r') as fl:
            nwps = json.load(fl)
        
        with open(path+'original_sim_params.json', 'r') as fl:
            spr = json.load(fl)        
    
        with open(path+'original_nest_openfield.music', 'r') as fl:
            nom = fl.readlines()
            
        with open(path+'original_openfield.json', 'r') as fl:
            opf = json.load(fl)


            
    

        nwps['place']['cells_prop']['max_fr'] = max_fr
        nwps['place']['cells_prop']['p_row_sigma'] = sig
        nwps['place']['cells_prop']['p_col_sigma'] = sig
        
        nwps['place']['cells_prop']['p_ncols'] = PC_N
        nwps['place']['cells_prop']['p_nrows'] = PC_N  
        nwps['place']['num_neurons'] = PC_N**2

        nwps['border']['cells_prop']['max_fr'] = 200# max_fr*1.5



        nom[9] = nom_update(nom[9], purt_cons)
        nom[22]  = nom_update(nom[22], purt_cons) 
        nom[56] = nom_update(nom[56], purt_cons) 
        nom[62] = 'discretize_p.out->nest.p_in_p[{}]\n'.format(PC_N**2)

        opf['RewardSender']['socket'] = opf['RewardSender']['socket'] + purt_cons
        opf['CommandReceiver']['socket'] = opf['CommandReceiver']['socket'] + purt_cons
        opf['ObservationSender']['socket'] = opf['ObservationSender']['socket'] + purt_cons


        

        m_ = np.round(m,3)
        spr['data_path'] = '../data/'+study_type+'/m-{}/tr1'.format(m_)
        spr['simtime'] = 151000
        spr['max_num_trs'] = 30
        spr['m'] = np.round(m,2)
        
        with open('network_params_spikingnet.json','w') as fl:
                    json.dump(nwps, fl,indent=2)
        with open('sim_params.json','w') as fl:
                    json.dump(spr, fl,indent=2)
        with open('openfield.json','w') as fl:
                    json.dump(opf, fl,indent=2)
        with open('nest_openfield.music', 'w') as f:
            for item in nom:
                f.write("%s" % item)


                    
        seed = str(seed)           

#        os.system('time ./run_sim_openfield_recursive.sh '+seed+' '+seed)  
 
