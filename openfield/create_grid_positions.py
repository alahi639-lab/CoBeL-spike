"""
this file makes the grid_pos.json file
"""
import os
import json
import numpy as np
import matplotlib.pyplot as plt

with open("network_params_spikingnet.json", "r") as f:
    net_dict = json.load(f)
with open("sim_params.json", "r") as f:
    sim_dict = json.load(f)


master_rng_seed = str(sim_dict['master_rng_seed']  )
data_dir = sim_dict['data_path']
main_data_dir = os.path.join(*data_dir.split('/')[0:-1])
fig_dir = os.path.join(main_data_dir,'fig-'+master_rng_seed)
fig_path = fig_dir+'/grid_positions.png'



ENV = sim_dict['environment']['openfield']

xmin_position=ENV['xmin_position']
xmax_position=ENV['xmax_position']
ymin_position=ENV['ymin_position']
ymax_position=ENV['ymax_position']

opn_fld_xlim=np.array([xmin_position,xmax_position])
opn_fld_ylim=np.array([ymin_position,ymax_position])


pos = []
p_pos=[]
g_pos=[]
b_pos=[]


ADD_PC = net_dict["place"]["num_neurons"]>0
ADD_GC = net_dict["grid"]["num_neurons"]>0
ADD_BC = net_dict["border"]["num_neurons"]>0


if ADD_PC:
    PC = net_dict['place']
    p_neurons_x = PC['cells_prop']['p_nrows']
    p_neurons_y = PC['cells_prop']['p_ncols']
    p_sig_x = PC['cells_prop']['p_row_sigma']
    p_sig_y = PC['cells_prop']['p_col_sigma']
    p_rep_index = PC['cells_prop']['rep_index']
    p_fr = PC['cells_prop']['max_fr']
    p_width = PC['spatial_prop']['width']
    p_height = PC['spatial_prop']['height']
    for i, x in enumerate(np.linspace(-p_width/2, p_width/2, p_neurons_x)):
        for j, y in enumerate(np.linspace(p_height/2, -p_height/2, p_neurons_y)):
            dummy=[float(x), float(y), float(p_sig_x), float(p_sig_y),p_rep_index,p_fr]
            pos.append(dummy)
            p_pos.append(dummy)

def gc_in_env(dummy, opn_fld_xlim, opn_fld_ylim):
    if dummy[0]>opn_fld_xlim[0] and dummy[0]< opn_fld_xlim[1]:
        if dummy[1]>opn_fld_ylim[0] and dummy[1]< opn_fld_ylim[1]:
            return dummy
    else:
        dummy[0] = dummy[0]-dummy[3]
    return dummy
if ADD_GC:
    '''
        pars[0]: horizontal offset of the grid
        pars[1]: vertical offset of the grid
        pars[2]: Lambda parameter
        pars[3]: kappa parameter
        pars[4]: place=0, grid=1, border=2
        pars[5]: max_fr
        '''
    GC = net_dict['grid']
    g_nrows = GC['cells_prop']['g_nrows']
    g_ncols = GC['cells_prop']['g_ncols']
    g_kappa = GC['cells_prop']['g_kappa']
    g_lambda = GC['cells_prop']['g_lambda']
    g_rep_index = GC['cells_prop']['rep_index']
    g_fr = GC['cells_prop']['max_fr']
    grid_start = [[-1.0,-1.0],[-1.0,0.0],[0.0,0.0],[0.0,-1.0]]
    RS = 0
    for k in range(len(g_nrows)):
        for j, y in enumerate(np.linspace(grid_start[k][1], grid_start[k][1]+g_lambda[k]*np.cos(np.pi/6), g_nrows[k],endpoint=False)):
            RS = RS+1
            for i, x in enumerate(np.linspace(grid_start[k][0],grid_start[k][0]+g_lambda[k], g_ncols[k],endpoint=False)):
                OFSET_X=(g_lambda[k]/2)/g_nrows[k]
                dummy=[x+(OFSET_X*RS), y, g_kappa[k], g_lambda[k],1,g_fr[k]]
                if 'disorder' in GC.keys():
                    dis = GC['disorder']
                    np.random.seed(sim_dict['master_rng_seed']+RS)
                    dummy[0]=dummy[0]+ np.random.uniform(-dis,dis,2)
                dummy = gc_in_env(dummy, opn_fld_xlim, opn_fld_ylim)
                pos.append(dummy)
                g_pos.append(dummy)

    np.random.RandomState(sim_dict['master_rng_seed'])
if ADD_BC:
    xmid_position=(xmin_position+xmax_position)/2
    ymid_position=(ymin_position+ymax_position)/2
    BC = net_dict['border']
    b_flag = BC['cells_prop']['flag']
    b_width = BC['cells_prop']['width']
    b_rep_index = BC['cells_prop']['rep_index']
    b_fr = BC['cells_prop']['max_fr']
    if b_flag:
        b_pos.append([xmax_position, ymid_position, b_width, xmax_position-b_width,b_rep_index,b_fr])
        b_pos.append([xmax_position, ymax_position, b_width, b_width,b_rep_index,b_fr])
        b_pos.append([xmid_position, ymax_position, ymax_position-b_width, b_width,b_rep_index,b_fr])
        b_pos.append([xmin_position, ymax_position, b_width, b_width,b_rep_index,b_fr])
        b_pos.append([xmin_position, ymid_position, b_width, xmax_position-b_width,b_rep_index,b_fr])
        b_pos.append([xmin_position, ymin_position, b_width, b_width,b_rep_index,b_fr])
        b_pos.append([xmid_position, ymin_position, ymax_position-b_width, b_width,b_rep_index,b_fr])
        b_pos.append([xmax_position, ymin_position, b_width, b_width,b_rep_index,b_fr])
for i in range(len(b_pos)):
    pos.append(b_pos[i])
with open("grid_pos.json", "w") as f:
    json.dump(pos, f)
p_posx=[]
p_posy=[]
for i in range(len(p_pos)):
    p_posx.append(p_pos[i][0])
    p_posy.append(p_pos[i][1])
g_posx=[]
g_posy=[]
for i in range(len(g_pos)):
    g_posx.append(g_pos[i][0])
    g_posy.append(g_pos[i][1])
b_posx=[]
b_posy=[]
for i in range(len(b_pos)):
    b_posx.append(b_pos[i][0])
    b_posy.append(b_pos[i][1])
plt.figure(figsize=(18, 12), dpi=100)
plt.scatter(p_posx,p_posy,label='{} Place Cells'.format(len(p_pos)), marker='.')
plt.scatter(g_posx,g_posy,label='{} Grid Cells'.format(len(g_pos)), marker='*')
plt.scatter(b_posx,b_posy,label='{} Border Cells'.format(len(b_pos)),marker='o')
plt.title('Location of cells')

if sim_dict['sim_env']=='openfield':
    plt.hlines(opn_fld_ylim[0],opn_fld_xlim[0],opn_fld_xlim[1],
                  color='grey', label='environment')
    plt.hlines(opn_fld_ylim[1],opn_fld_xlim[0],opn_fld_xlim[1],
                  color='grey')
    plt.vlines(opn_fld_xlim[0],opn_fld_ylim[0],opn_fld_ylim[1],
                  color='grey')
    plt.vlines(opn_fld_xlim[1],opn_fld_ylim[0],opn_fld_ylim[1],
                  color='grey')
plt.legend(loc='center left', bbox_to_anchor=(1, 0.5))
plt.savefig(fig_path)
#plt.show()
#print(pos)
