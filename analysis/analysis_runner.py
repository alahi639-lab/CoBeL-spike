import os
import json 
import numpy as np
from analysis import SpikefileNest as spk
from analysis import PositionFile as pos
from analysis import Weight as W
from analysis import MultipleAnalysis as MA
from analysis import BehavioralPerformance as BP
from analysis import RepresentationVisualization as RV



def print_report(vis_name, error_type, error=None):
    YELLOW = '\033[33m'
    RESET = '\033[0m'
    if error_type == "done":
        print("\nThe visualisation of the {} is done without error!\n".format(vis_name))
    elif error_type == "error":
        print(YELLOW)
        print("\nThe visualisation of the {} is not possible due to an error!\n".format(vis_name))
        if error is not None:
            print(f'{type(error)} : {error}')
        print()
        print(RESET)
    elif error_type == "invalid":
        print(YELLOW)
        print("\nThe visualisation of the {} is not possible (only one cell population was found in current simulation)\n".format(vis_name))
        print(RESET)
    elif error_type == "not demanded!":
        print("\nThe visualisation of the {} is not demanded!\n".format(vis_name))


# Function to plot firing maps
def plot_firing_maps_dict(firing_format, sim_dict, fig_p):
    try:
        if 'data_path' not in sim_dict:
            raise ValueError("Data path not found in sim_dict.")
        repres_vis = RV(sim_dict['data_path'], flname='grid_pos.json', fig_path=fig_p,
                        cal_covarage=True, firing_rate_quota=0.75,
                        param_file={'sim': 'sim_params.json',
                                    'net': 'network_params_spikingnet.json',
                                    'env': 'env_params.json'}, resolution=300)
        repres_vis.plot_firing_maps(frm=firing_format, plot_inds=True, show_obs=True)
        print_report("FIRINGMAP", "done")
    except ValueError as e:
        print_report("FIRINGMAP", "error", e)

    
# Function to plot trajectories
def plot_trajectories(pos_obj,  frmt, shape, subplot_ids):
    try:
        pos_obj.read_pos_file()
        pos_obj.plot_rat_pos(shape,subplot_ids, formats=frmt, title=True, legend_loc='out')

        print("Trajectories are plotted!")
    except ValueError:
        print_report("TRAJECTORY", "error")


# Function to plot occupancy
def plot_occupancy(pos_obj, config):
    try:
        pos_obj.plot_occupancy(
            start=config['start'],
            end=config['end'],
            buckets=config['buckets'],
            formats=config['formats'],
            show_obstacles=config['show_obstacles']
        )
        print("Occupancy plotted!")
    except ValueError:
        print_report("OCCUPANCY", "error")


# Function to plot intergoal trajectory
def plot_intergoal_trajectory(pos_obj, config):
    try:
        pos_obj.read_pos_file()
        pos_obj.plot_intergoal_trajectory(
            start=config['start'],
            end=config['end'],
            formats=config['formats'],
            title=config['title'],
            legend_loc=config['legend_loc'],
            show_obstacles=config['show_obstacles']
        )
        print("Intergoal trajectories are plotted!")
    except (ValueError, IndexError) as e:
        print_report("INTERGOAL_TRAJ", "error", e)


# Function to plot intergoal occupancy
def plot_intergoal_occupancy_dict(pos_obj, config):
    try:
        pos_obj.read_pos_file()
        pos_obj.plot_intergoal_occupancy(
            start=config["start"],
            end=config["end"],
            buckets=config["buckets"],
            formats=config["formats"],
            show_obstacles=config['show_obstacles']
        )
        print("Intergoal occupancy plotted!")
    except (ValueError, IndexError) as e:
        print_report("INTERGOAL_OCC", "error", e)


# Function to plot animation
def plot_animation(sim_dict, fig_p, flname):
    try:
        animation = MA(path=sim_dict['data_path'],
                       flname_dict=flname,
                       fig_path=fig_p)
        
        animation.animate_tr_by_tr_loc(frame_dur=20, summary=False, dpi=200)
        print_report("ANIMATION", "done")
    except ValueError:
        print_report("ANIMATION", "error")


# Function to plot average firing rate of cells
def plot_avg_fr_population(sim_dict, tr_times, fig_p, cell_type):
    try:
        filename = f"{cell_type.lower()}-0.gdf"
        spk_obj = spk(data_path=sim_dict['data_path'], filename=filename, fig_path=fig_p)
        spk_obj.plot_avg_fr(fig_filename=cell_type, tr_times=tr_times, frm='png')
        print_report(f"AVR_FR_{cell_type.upper()}", "done")
    except (ValueError, FileNotFoundError):
        print_report(f"AVR_FR_{cell_type.upper()}", "error")


def plot_vector_fields_and_stack(sim_dict, fig_p, stack=False):
    try:
        cell_populations = ['place', 'grid', 'border']
        for pop in cell_populations:
            try:
                w_obj = W(data_path=sim_dict['data_path'], filename=pop+'-0.csv', fig_path=fig_p, times=np.array([0.0]), quiet=True)
                w_obj.vector_field_batch(frm='pdf', cell_type=pop)
            except FileNotFoundError:
                pass
        print_report("VEC_FIELD", "done")
    except ValueError:
        print_report("VEC_FIELD", "error")

    if stack:
        try:
            cell_populations = ['border']
            for pop in cell_populations:
                    w_obj = W(data_path=sim_dict['data_path'], filename=pop+'-0.csv', fig_path=fig_p, times=np.array([0.0]), quiet=True)
                    w_obj.read_files(cell_type=pop)
                    w_obj.plot_vector_field_stack(frm='png', cell_type=pop, plot_ind=True)
            print_report("VEC_FIELD_STACK", "done")
        except ValueError:
            print_report("VEC_FIELD_STACK", "error")


def plot_vector_field_stack_dict(sim_dict, fig_p, config):
    try:
        w_obj = W(data_path=sim_dict['data_path'], filename='place-0.csv', fig_path=fig_p, times=np.array([0.0]), quiet=True)
        w_obj.plot_vector_field_stack(
            fl_suffix=config['fl_suffix'],
            frm=config['frm'],
            plot_ind=config['plot_ind'],
            cell_type=config['cell_type']
        )
    except ValueError:
        print_report("VEC_FIELD_COMPLETE", "error")
    except FileNotFoundError:
        print_report("VEC_FIELD_COMPLETE", "invalid")


# Function to plot vector field (complete)
def plot_vector_field_complete(sim_dict, fig_p, config):
    try:
        w_obj = W(data_path=sim_dict['data_path'], filename='place-0.csv', fig_path=fig_p, times=np.array([0.0]), quiet=True)
        w_obj.plot_vector_field_all(
            fl_suffix=config['fl_suffix'],
            frm=config['frm']
        )
        print_report("VEC_FIELD_COMPLETE", "done")
    except ValueError:
        print_report("VEC_FIELD_COMPLETE", "error")
    except FileNotFoundError:
        print_report("VEC_FIELD_COMPLETE", "invalid")


# Function to plot weight change
def plot_weight_change(sim_dict, fig_p):
    try:
        w_obj = W(data_path=sim_dict['data_path'], filename='place-0.csv', fig_path=fig_p, times=np.array([0.0]), quiet=True)
        w_obj.delta_w_helper(n_t=2, plot_all=True)
        print_report("WEIGHT_CHANGE", "done")
    except ValueError:
        print_report("WEIGHT_CHANGE", "error")


# Function to plot rotated weight change
def plot_weight_change_rotated(sim_dict, fig_p):
    try:
        w_obj = W(data_path=sim_dict['data_path'], filename='place-0.csv', fig_path=fig_p, times=np.array([0.0]), quiet=True)
        w_obj.delta_w_helper(tr_list=[[1,4], [5,5], [6,10]], plot_all=False, rotate_dir=(0,1), calc_all_goals=False)
        print_report("WEIGHT_CHANGE_ROTATED", "done")
    except ValueError:
        print_report("WEIGHT_CHANGE_ROTATED", "error")


# Function to calculate and plot DTW Trial vs Trial
def plot_DTW_trial_vs_trial(pos_obj):
    try:
        pos_obj.read_pos_file()
        pos_obj.calc_DTW((1,3), w=None)
        print("DTW plotted!")
    except ValueError:
        print_report("DTW", "error")


# Function to calculate and plot DTW vs Optimal Path
def plot_DTW_vs_optimal_path(pos_obj):
    try:
        pos_obj.read_pos_file()
        pos_obj.calc_DTW_optimal(calc_all_goals=True)
        print("DTW_opt plotted!")
    except ValueError:
        print_report("DTW_OPT", "error")


# Function to plot performance
def plot_performance_dict(sim_dict, fig_p,perf_params, perf_plots):
        beh_obj = BP({'nest_data_path': sim_dict['data_path'],
                      'param_path': sim_dict['data_path']}, #os.path.join(*sim_dict['data_path'].split('/')[0:-1])},
                     {'tr_time_pos': 'locs_time.dat',
                      'param_file': {'sim': 'sim_params.json', 
                                     'net': 'network_params_spikingnet.json',
                                     'env': 'env_params.json'}},
                     fig_path=fig_p, reset_summary_file=True, perf_params=perf_params)
        beh_obj.get_performance()
        beh_obj.plot_performance(perf_plots=perf_plots)


def main():
    with open('../openfield/sim_params.json', 'r') as fl:
        sim_config = json.load(fl)

        
    seed = sim_config['master_rng_seed']    
    fig_p = os.path.join(*sim_config['data_path'].split('/')[0:-1], 'fig-{}/'.format(seed))
    
    print(f"fig_path is: {fig_p}")

    pos_obj = pos(data_path=sim_config['data_path'], filename='locs_time.dat', fig_path=fig_p)
    tr_times = pos_obj.get_times_from_pos_file()
    
    with open('../openfield/analysis_config.json', 'r') as f:
        config = json.load(f)
    
    #TODO: check
    if config["TRAJECTORY"]["active"]:
        traj_format = config["TRAJECTORY"]["format"]
        indv_plots = config["TRAJECTORY"]["indv_plots"]
        subplot = config["TRAJECTORY"]["subplot"]

        if indv_plots:
            plot_trajectories(pos_obj, [traj_format], shape=[3, 3], subplot_ids=None)

        if subplot["active"]:
            subplot_ids = subplot["trail_ids"]
            shape = subplot["shape"]
            plot_trajectories(pos_obj, [traj_format], shape, subplot_ids)
    
    #TODO: check
    if config['FIRINGMAP']["active"]:
        firing_format = config["FIRINGMAP"]["format"]
        plot_firing_maps_dict(firing_format, sim_config, fig_p)

    #TODO: check
    if config['AVR_FR']["active"]:
        active_populations = config['AVR_FR']['pop']
        
        for pop in active_populations:
            plot_avg_fr_population(sim_config, tr_times, fig_p, pop)
    
    #TODO: check
    if config['ANIMATION']["active"]:
        flname = config['ANIMATION']["flname"]
        plot_animation(sim_config, fig_p, flname)

    #TODO: check
    if config['VEC_FIELD']["active"]:
        stack = config['VEC_FIELD']["stack"]
        plot_vector_fields_and_stack(sim_config, fig_p, stack)

    if config['OCCUPANCY']['active']:
        plot_occupancy(pos_obj, config['OCCUPANCY'])

    if config['INTERGOAL_TRAJ']['active']:
        plot_intergoal_trajectory(pos_obj, config['INTERGOAL_TRAJ'])

    if config['INTERGOAL_OCC']['active']:
        plot_intergoal_occupancy_dict(pos_obj, config['INTERGOAL_OCC'])

    if config['VEC_FIELD_STACK']['active']:
        plot_vector_field_stack_dict(sim_config, fig_p, config['VEC_FIELD_STACK'])

    if config['VEC_FIELD_COMPLETE']['active']:
        plot_vector_field_complete(sim_config, fig_p, config['VEC_FIELD_COMPLETE'])

    if plots.get('WEIGHT_CHANGE', True):
        plot_weight_change(sim_config, fig_p)
    
    if plots.get('WEIGHT_CHANGE_ROTATED', True):
        plot_weight_change_rotated(sim_config, fig_p)
    if plots.get('DTW', True):
        plot_DTW_trial_vs_trial(pos_obj)

    if config['DTW_OPT']:
        plot_DTW_vs_optimal_path(pos_obj)

    #TODO: check
    if config['PERFORMANCE']["active"]:
        perf_params = config['PERFORMANCE']['perf_params']
        perf_plots = config['PERFORMANCE']['perf_plots']

        plot_performance_dict(sim_config, fig_p, perf_params, perf_plots)

if __name__ == "__main__":
    main()



    



    

    
