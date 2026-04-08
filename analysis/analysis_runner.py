"""
This file analyses and visualizes the raw results of the simulation
"""
import os
import json
import pandas as pd
import numpy as np
import analysis.SpikefileNest as spk
from analysis import SpikefileNest as spk
from analysis import PositionFile as pos
from analysis import Weight as W
from analysis import Rest as Rst
from analysis import MultipleAnalysis as MA
from analysis import BehavioralPerformance as BP
from analysis import RepresentationVisualization as RV


PLOT_FIRINGMAP = False 
PLOT_TRAJECTORY = True
PLOT_OCCUPANCY = False
PLOT_INTERGOAL_TRAJ = False
PLOT_INTERGOAL_OCC = False

ANIMATION = False
PLOT_AVR_FR_BORDER = False 
PLOT_AVR_FR_PLACE = False
PLOT_AVR_FR_ACTION = False 
PLOT_VEC_FIELD = False
PLOT_VEC_FIELD_STACK = False
PLOT_VEC_FIELD_COMPLETE = False
PLOT_WEIGHT_CHANGE = False
PLOT_WEIGHT_CHANGE_ROTATED = False
DTW = False
DTW_OPT = False
PLOT_PERFORMANCE = False
Plot_CHAIN_Weight_Graph = False
Plot_Weight_Graph_Layer2= False
PLOT_VEC_FIELD_Place_Layer2=False
PLOT_AVR_FR_LAYER2 = False
PLOT_AVR_W_PL_L2 = False
PLOT_W_L2_L2 = False   # Does not work; W.compute_avrg_weight_matrix() not implemented
PLOT_REST = False



# System call
os.system("")


# Class of different styles
class style():
    BLACK = '\033[30#m'
    RED = '\033[31m'
    GREEN = '\033[32m'
    YELLOW = '\033[33m'
    BLUE = '\033[34m'
    MAGENTA = '\033[35m'
    CYAN = '\033[36m'
    WHITE = '\033[37m'
    UNDERLINE = '\033[4m'
    RESET = '\033[0m'

open_existing_sim = False 
if open_existing_sim:
    sim_params_path = "../data/tmaze/agent0_03-13_10:46:52/sim_params.json"
    print("Running analysis with past data from agent0_03-13_10:46:52")
else:
    sim_params_path = '../network/sim_params.json'
    
with open(sim_params_path, 'r') as fl:
    sim_dict = json.load(fl)
seed = sim_dict['master_rng_seed']    
data_path = sim_dict['data_path']  
  
fig_p = sim_dict['fig_path']
    
pos_obj = pos(data_path=data_path, filename='locs_time.dat', fig_path=fig_p)
tr_times = pos_obj.get_times_from_pos_file()
    

def print_report(vis_name, error_type, error=None):
    """
    Prints the status of the visualisation
    """
    if error_type == "done":
        print("\nThe visualisation of the {} is done without error!\n".format(vis_name))
    elif error_type == "error":
        print(style.YELLOW)
        print("\nThe visualisation of the {} is not possible due to an error!\n".format(vis_name))
        if error is not None:
            print(f'{type(error)} : {error}')
        print()
        print(style.RESET)
    elif error_type == "invalid":
        print(style.YELLOW)
        print("\nThe visualisation of the {} is not possible (only one cell population was found in current simulation)\n".format(vis_name))
        print(style.RESET)
    elif error_type == "not demanded!":
        print("\nThe visualisation of the {} is not demanded!\n".format(vis_name))


VIS_NAME = "'firingmap(s)'"
if PLOT_FIRINGMAP:
    try:
        repres_vis = RV(sim_dict['data_path'], flname='grid_pos.json', fig_path=fig_p,
                        cal_covarage=True, firing_rate_quota=0.75,
                        param_file={'sim': 'sim_params.json', 
                                    'net': 'network_params_spikingnet.json',
                                    'env': 'env_params.json'}, resolution=300)
        repres_vis.plot_firing_maps(frm='png', plot_inds=True, show_obs=True)
        print_report(VIS_NAME, "done")
    except ValueError:
        print_report(VIS_NAME, "error")
else:
    print_report(VIS_NAME, "not demanded!")

VIS_NAME = "'trajectories'"
if PLOT_TRAJECTORY:
    try:
        pos_obj.read_pos_file()
        pos_obj.plot_rat_pos(formats=['png'], title=False, legend_loc='out')
        print("Trajectories are plotted!")
    except ValueError:
        print_report(VIS_NAME, "error")
else:
    print_report(VIS_NAME, "not demanded!")
    
VIS_NAME = "'occupancy'"
if PLOT_OCCUPANCY:
    try:
#        pos_obj.read_pos_file()
        pos_obj.plot_occupancy()
        print("Occupancy plotted!")
    except ValueError:
        print_report(VIS_NAME, "error")
else:
    print_report(VIS_NAME, "not demanded!")
    
VIS_NAME = "'intergoal trajectory'"
if PLOT_INTERGOAL_TRAJ:
    try:
        pos_obj.read_pos_file()
        pos_obj.plot_intergoal_trajectory(7, 9)
        print("intergoal trajectories are plotted!")
    except (ValueError, IndexError) as e:
        print_report(VIS_NAME, "error", e)
else:
    print_report(VIS_NAME, "not demanded!")
    
VIS_NAME = "'intergoal occupancy'"
if PLOT_INTERGOAL_OCC:
    try:
        pos_obj.read_pos_file()
        pos_obj.plot_intergoal_occupancy(7, 9)
        print("intergoal occupancy plotted!")
    except (ValueError, IndexError) as e:
        print_report(VIS_NAME, "error", e)
else:
    print_report(VIS_NAME, "not demanded!")


VIS_NAME = "'plot_rest'"
if PLOT_REST:
    Rest_plots = Rst(data_path=sim_dict['data_path'], fig_path=fig_p)
    #Rest_plots.plot_average_voltage()
    Rest_plots.burst_trajectories()
    print_report(VIS_NAME, "done")
else:
    print_report(VIS_NAME, "not demanded!")







VIS_NAME = "'average firing rate of border cells'"
if PLOT_AVR_FR_BORDER:
    try:
        cell_type = 'obstacle'
        spk_obj = spk(data_path=sim_dict['data_path'], filename=f'{cell_type}-0.gdf', fig_path=fig_p)
        spk_obj.plot_avg_fr(fig_filename='obstacle', tr_times=tr_times, frm='png')
        print_report(VIS_NAME, "done")
    except ValueError:
        print_report(VIS_NAME, "error")

VIS_NAME = "'average firing rate of place/grid cells'"
if PLOT_AVR_FR_PLACE:
    try:
        spk_obj = spk(data_path=sim_dict['data_path'], filename='place-0.gdf', fig_path=fig_p)
        spk_obj.plot_avg_fr(fig_filename='place', tr_times=tr_times, frm='png')
        print_report(VIS_NAME, "done")
    except ValueError:
        print_report(VIS_NAME, "error")
else:
    print_report(VIS_NAME, "not demanded!")

VIS_NAME = "'average firing rate of action neurons'"
if PLOT_AVR_FR_ACTION:
    try:
        spk_obj = spk(data_path=sim_dict['data_path'], filename='action-0.gdf', fig_path=fig_p)
        spk_obj.plot_avg_fr(fig_filename='action',tr_times=tr_times, frm='png')
        print_report(VIS_NAME, "done")
    except ValueError:
        print_report(VIS_NAME, "error")
else:
    print_report(VIS_NAME, "not demanded!")
 
VIS_NAME = "'average firing rate of layer2 neurons'"
if PLOT_AVR_FR_LAYER2:
    try:
        spk_obj = spk(data_path=sim_dict['data_path'], filename='layer2-0.gdf', fig_path=fig_p)
        # spk_obj.plot_avg_fr(fig_filename='layer2',tr_times=tr_times, frm='png')
        spk_obj.plot_avg_fr_cmap(tr_times=tr_times)
        print_report(VIS_NAME, "done")
    except ValueError:
        print_report(VIS_NAME, "error")
else:
    print_report(VIS_NAME, "not demanded!") 
 
 
    
VIS_NAME = "'vector fields'"
if PLOT_VEC_FIELD:
    try:
        #cell_populations = ['place', 'grid', 'border']
        cell_populations = ['layer2']
        for pop in cell_populations:
            try:
                w_obj = W(data_path=sim_dict['data_path'], filename=pop+'-0.csv', fig_path=fig_p, times=np.array([0.0]), quiet=True)
                w_obj.vector_field_batch(frm='pdf', cell_type=pop)
            except FileNotFoundError:
                pass
    except ValueError:
        print_report(VIS_NAME, "error")
    print_report(VIS_NAME, "done")
else:
    print_report(VIS_NAME, "not demanded!")
 
VIS_NAME = "'vector field (stack)'"
if PLOT_VEC_FIELD_STACK:
    try:
#        cell_populations = ['place', 'grid', 'border']
        cell_populations = ['layer2']
        for pop in cell_populations:
            try:
                w_obj = W(data_path=sim_dict['data_path'], filename=pop+'-0.csv', fig_path=fig_p, times=np.array([0.0]), quiet=True)
                w_obj.read_files(cell_type=pop)
                w_obj.plot_vector_field_stack(frm='png', cell_type=pop, plot_ind=True)
            except FileNotFoundError:
                pass
    except ValueError:
        print_report(VIS_NAME, "error")
    print_report(VIS_NAME, "done")
else:
    print_report(VIS_NAME, "not demanded!")

VIS_NAME = "'vector field (complete)'"
if PLOT_VEC_FIELD_COMPLETE:
    try:
        w_obj = W(data_path=sim_dict['data_path'], filename='layer2-0.csv', fig_path=fig_p, times=np.array([0.0]), quiet=True)
        w_obj.plot_vector_field_all(frm='png')
        print_report(VIS_NAME, "done")
    except ValueError:
        print_report(VIS_NAME, "error")
    except FileNotFoundError:
        print_report(VIS_NAME, "invalid")
else:
    print_report(VIS_NAME, "not demanded!")



VIS_NAME = "'vector field (place-layer2)'"
if PLOT_VEC_FIELD_Place_Layer2:
    times=np.arange(1.0,sim_dict["simtime"],4)
    try:
        w_obj = W(data_path=sim_dict['data_path'], filename='place-l2-0.csv', fig_path=fig_p, times=times)
        w_obj.read_files(cell_type='place_to_layer2')
        w_obj.plot_vector_field_layer2(frm='png')
        print_report(VIS_NAME, "done")
    except ValueError:
        print_report(VIS_NAME, "error")
else:
    print_report(VIS_NAME, "not demanded!")


VIS_NAME = "'weight_graph (layer2)'"
if Plot_Weight_Graph_Layer2:
    try:
        w_obj = W(data_path=sim_dict['data_path'], filename='l2-l2-0.csv', fig_path=fig_p, times=np.array([0.0]))
        #w_obj.read_files(cell_type='layer2_to_layer2')
        w_obj.plot_weight_graph_layer2(cell_type='layer2_to_layer2',plot_type='vector',fl_suffix='',frm='pdf')
        
        
        w_obj = W(data_path=sim_dict['data_path'], filename='l2-l2inh-0.csv', fig_path=fig_p, times=np.array([0.0]))
        #w_obj.read_files(cell_type='layer2_to_layer2')
        w_obj.plot_weight_graph_layer2(cell_type='layer2_to_layer2_inh',plot_type='vector',fl_suffix='',frm='pdf')
        
        
        print_report(VIS_NAME, "done")
    except ValueError:
        print_report(VIS_NAME, "error")
else:
    print_report(VIS_NAME, "not demanded!")



VIS_NAME = "'weight_graph_chain(layer2)'"
if Plot_CHAIN_Weight_Graph:
    try:
        w_obj = W(data_path=sim_dict['data_path'], filename='l2-l2-0.csv', fig_path=fig_p, times=np.array([0.0]))
        #w_obj.read_files(cell_type='chain')
        w_obj.plot_weight_graph_layer2(cell_type='chain',fl_suffix='',frm='pdf')
        

        
        
        print_report(VIS_NAME, "done")
    except ValueError:
        print_report(VIS_NAME, "error")
else:
    print_report(VIS_NAME, "not demanded!")





VIS_NAME= "'avrg weight (place-layer2)'"
if PLOT_AVR_W_PL_L2:
    print('simtime='+str(sim_dict["simtime"]))
    times=np.linspace(0.0,sim_dict["simtime"],8)
    try:
        w_obj = W(data_path=sim_dict['data_path'], filename='place-l2-0.csv', fig_path=fig_p)
        w_obj.read_files(cell_type='place_to_layer2')
        w_obj.plot_W_mean()
        print_report(VIS_NAME, "done")
    except ValueError:
        print_report(VIS_NAME, "error")
else:
    print_report(VIS_NAME, "not demanded!")

VIS_NAME = "'avrg weight (layer2-layer2)'"
if PLOT_W_L2_L2:
     times=np.linspace(0.0,sim_dict["simtime"],8)
     try:
         w_obj = W(data_path=sim_dict['data_path'], filename='layer2-0.csv', fig_path=fig_p)
         w_obj.read_files(cell_type='layer2_to_layer2')
         w_obj.plot_W_mean()
         print_report(VIS_NAME, "done")
     except ValueError:
         print_report(VIS_NAME, "error")
else:
     print_report(VIS_NAME, "not demanded!")
    






VIS_NAME = "'weight change'"
if PLOT_WEIGHT_CHANGE:
    try:
        w_obj = W(data_path=sim_dict['data_path'], filename='layer2-0.csv', fig_path=fig_p, times=np.array([0.0]), quiet=True)
        w_obj.delta_w_helper(n_t=2, plot_all=True)
        print_report(VIS_NAME, "done")
    except ValueError:
        print_report(VIS_NAME, "error")
else:
    print_report(VIS_NAME, "not demanded!")


VIS_NAME = "'rotated weight change'"
if PLOT_WEIGHT_CHANGE_ROTATED:
    try:
        w_obj = W(data_path=sim_dict['data_path'], filename='layer2-0.csv', fig_path=fig_p, times=np.array([0.0]), quiet=True)
        w_obj.delta_w_helper(tr_list=[[1,4], [5,5], [6,10]], plot_all=False, rotate_dir=(0,1))
        print_report(VIS_NAME, "done")
    except ValueError:
        print_report(VIS_NAME, "error")
else:
    print_report(VIS_NAME, "not demanded!")
    
VIS_NAME = "'animation'"
if ANIMATION:
    #try:
        animation = MA(path=sim_dict['data_path'],
                        flname_dict=[['loc','action_ring'],['2d-layer2','2d-layer2_inh']],
                        fig_path=fig_p)
        animation.animate_tr_by_tr_loc(frame_dur=5, summary=False)
        #animation.plot_rat_pos_tr_by_tr_loc()
        print_report(VIS_NAME, "done")
#    except ValueError:
#        print_report(VIS_NAME, "error")
else:
    print_report(VIS_NAME, "not demanded!")
   
    
VIS_NAME = "'DTW Trial vs Trial'"
if DTW:
    try:
        pos_obj.read_pos_file()
        pos_obj.calc_DTW((1,3), w=None)
        print("DTW plotted!")
    except ValueError:
        print_report(VIS_NAME, "error")
else:
    print_report(VIS_NAME, "not demanded!")
    
VIS_NAME = "'DTW vs Optimal Path'"
if DTW_OPT:
    try:
        pos_obj.read_pos_file()
        pos_obj.calc_DTW_optimal()
        print("DTW_opt plotted!")
    except ValueError:
        print_report(VIS_NAME, "error")
else:
    print_report(VIS_NAME, "not demanded!")

VIS_NAME = "'performance'"
if PLOT_PERFORMANCE:
#    try:
        
        # Preffered parameters to write to performance log
        perf_params = [
                'seed',
                'p_ncols',
                'p_sigma',
                'A_plus',
                'A_minus',
                'p_max_fr',
                'tr_duration',
                'traj_length',
                'goal_size1',
                'proximity',
                'DTW_opt',
                ]
        
        # Preffered values to plot in performance plot
        perf_plots = [
                'tr_duration', 
                'traj_length', 
                'DTW_opt',
                ]
        
        beh_obj = BP({'nest_data_path': sim_dict['data_path'],
                      'param_path': sim_dict['data_path']}, #os.path.join(*sim_dict['data_path'].split('/')[0:-1])},
                     {'tr_time_pos': 'locs_time.dat',
                      'param_file': {'sim': 'sim_params.json', 
                                     'net': 'network_params_spikingnet.json',
                                     'env': 'env_params.json'}},
                     fig_path=fig_p, reset_summary_file=True, perf_params=perf_params)
        beh_obj.get_performance()
        beh_obj.plot_performance(perf_plots=perf_plots)
        print_report(VIS_NAME, "done")
#    except ValueError:
#        print_report(VIS_NAME, "error")
else:
    print_report(VIS_NAME, "not demanded!")

# os.system("rm -rf "+sim_dict['data_path'])
#os.system("rm "+sim_dict['data_path']+'/agents_location.dat')
print("DONE!!!!")
