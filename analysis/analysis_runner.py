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


def error_block(analysis_case, f, *args, **kwargs):
    try:
        out = f(*args, **kwargs)
        if analysis_case is not None:
            print_report(analysis_case, "done")
        return out
    except ValueError as e:
        if analysis_case is None:
            print_report(f.__name__, "error", e)
        else:
            print_report(analysis_case, "error", e)
        return None


def create_pos_obj(sim_config, fig_p, config):
    if (
        config["TRAJECTORY"]["active"] or
        config["TRAJECTORY"]["subplot"]["active"] or
        config["TRAJECTORY_GIF"]["active"] or
        config["TRAJECTORY_3D"]["active"] or
        config['AVR_FR']["active"] or
        config['OCCUPANCY']['active'] or
        config['INTERGOAL_OCC']['active'] or
        config['DTW']['active'] or
        config['DTW_OPT']['active']
    ):
        print("Create pos obj")
        pos_obj = pos(data_path=sim_config['data_path'], filename='locs_time.dat', fig_path=fig_p)
        pos_obj.read_pos_file()
        return pos_obj
    return None


def create_weight_obj(sim_config, fig_p, config):
    if (
        config['VEC_FIELD']["active"] or
        config['VEC_FIELD_STACK']['active'] or
        config['VEC_FIELD_COMPLETE']['active'] or
        config['WEIGHT_CHANGE']['active'] or
        config['WEIGHT_CHANGE_ROTATED']['active']
    ):
        print("Create weight obj")
        w_obj = W(data_path=sim_config['data_path'], cell_type=config['w_obj']['cell_type'], fig_path=fig_p, times=np.array([0.0]), quiet=True)
        w_obj.read_files(cell_type=config['w_obj']['cell_type'], quiet=True)
        return w_obj
    return None


def create_beh_obj(sim_config, fig_p, config):
    if (
        config['PERFORMANCE']["active"]
    ):
        beh_obj = BP(
            {
                'nest_data_path': sim_config['data_path'],
                'param_path': sim_config['data_path']
            },
            {
                'tr_time_pos': 'locs_time.dat',
                'param_file': {
                    'sim': 'sim_params.json', 
                    'net': 'network_params_spikingnet.json',
                    'env': 'env_params.json'
                }
            },
            fig_path=fig_p, 
            reset_summary_file=True, 
            perf_params=config['beh_obj']['perf_params']
        )
        beh_obj.get_performance()
        return beh_obj
    return None
        

def main():
    with open('../simulator/parameter_sets/current_parameter/sim_params.json', 'r') as fl:
        sim_config = json.load(fl)
    
    with open('../simulator/parameter_sets/current_parameter/analysis_config.json', 'r') as f:
        config = json.load(f)

    fig_p = os.path.join(*sim_config['data_path'].split('/')[0:-1], 'fig-{}/'.format(sim_config['master_rng_seed'] ))
    pos_obj = create_pos_obj(sim_config, fig_p, config)
    w_obj = create_weight_obj(sim_config, fig_p, config)
    beh_obj = create_beh_obj(sim_config, fig_p, config)

    print(f"fig_path is: {fig_p}")
    
    if config["TRAJECTORY"]["active"]:
        error_block(
            "TRAJECTORY", 
            pos_obj.plot_rat_pos,
            formats=config["TRAJECTORY"]["format"], 
            title=config["TRAJECTORY"]["title"], 
            legend_loc=config["TRAJECTORY"]["legend_loc"],
            ticksize = config["TRAJECTORY"]["ticksize"],
            linewidth = config["TRAJECTORY"]["linewidth"],
            markersize = config["TRAJECTORY"]["markersize"],
            titlesize = config["TRAJECTORY"]["titlesize"],
            legendsize = config["TRAJECTORY"]["legendsize"],
            show_obstacle=config["TRAJECTORY"]["show_obstacle"],
            show_velocity=config["TRAJECTORY"]["show_velocity"]
        )

    if config["TRAJECTORY_SUBPLOT1"]["active"]:
        error_block(
            "TRAJECTORY_SUBPLOT1", 
            pos_obj.subplot_rat_pos1,
            subplot_ids = config["TRAJECTORY_SUBPLOT1"]["subplot_ids"],
            formats = config["TRAJECTORY_SUBPLOT1"]["format"], 
            title = config["TRAJECTORY_SUBPLOT1"]["title"], 
            legend_loc = config["TRAJECTORY_SUBPLOT1"]["legend_loc"],
            ticksize = config["TRAJECTORY_SUBPLOT1"]["ticksize"],
            linewidth = config["TRAJECTORY_SUBPLOT1"]["linewidth"],
            markersize = config["TRAJECTORY_SUBPLOT1"]["markersize"],
            titlesize = config["TRAJECTORY_SUBPLOT1"]["titlesize"],
            legendsize = config["TRAJECTORY_SUBPLOT1"]["legendsize"],
            show_obstacle = config["TRAJECTORY_SUBPLOT1"]["show_obstacle"],
            show_velocity=config["TRAJECTORY_SUBPLOT1"]["show_velocity"]
        )

    if config["TRAJECTORY_SUBPLOT2"]["active"]:
        error_block(
            "TRAJECTORY_SUBPLOT2", 
            pos_obj.subplot_rat_pos2,
            shape = config["TRAJECTORY_SUBPLOT2"]["shape"],
            formats = config["TRAJECTORY_SUBPLOT2"]["format"], 
            title = config["TRAJECTORY_SUBPLOT2"]["title"], 
            legend_loc = config["TRAJECTORY_SUBPLOT2"]["legend_loc"],
            ticksize = config["TRAJECTORY_SUBPLOT2"]["ticksize"],
            linewidth = config["TRAJECTORY_SUBPLOT2"]["linewidth"],
            markersize = config["TRAJECTORY_SUBPLOT2"]["markersize"],
            titlesize = config["TRAJECTORY_SUBPLOT2"]["titlesize"],
            legendsize = config["TRAJECTORY_SUBPLOT2"]["legendsize"],
            show_obstacle = config["TRAJECTORY_SUBPLOT2"]["show_obstacle"],
            show_velocity=config["TRAJECTORY_SUBPLOT2"]["show_velocity"]
        )
    
    if config["TRAJECTORY_GIF"]["active"]:
        error_block(
            "TRAJECTORY_GIF",
            pos_obj.animate_rat_pos,
            title = config["TRAJECTORY_GIF"]["title"], 
            reset_time = config["TRAJECTORY_GIF"]["reset_time"],
            show_obstacle = config["TRAJECTORY_GIF"]["show_obstacle"],
            add_legend = config["TRAJECTORY_GIF"]["add_legend"],
            frame_dur = config["TRAJECTORY_GIF"]["frame_dur"],
            last_frame_dur = config["TRAJECTORY_GIF"]["last_frame_dur"],
            fps_multiplier = config["TRAJECTORY_GIF"]["fps_multiplier"],
            dpi = config["TRAJECTORY_GIF"]["dpi"]
        )

    if config["TRAJECTORY_3D"]["active"]:
        error_block(
            "TRAJECTORY_3D",
            pos_obj.plot_rat_pos_3d,
            formats = config["TRAJECTORY_3D"]["formats"], 
            colorbar_axis = config["TRAJECTORY_3D"]["colorbar_axis"],
            title = config["TRAJECTORY_3D"]["title"],
            legend_loc = config["TRAJECTORY_3D"]["legend_loc"] 
        )
    
    if config['FIRINGMAP']["active"]:
        if 'data_path' not in sim_config:
            raise ValueError("Data path not found in sim_dict.")
        
        repres_vis = error_block(
            None,
            RV,
            sim_config['data_path'],
            flname='grid_pos.json',
            fig_path=fig_p,
            cal_covarage=config['FIRINGMAP']['cal_coverage'],
            firing_rate_quota=config['FIRINGMAP']['firing_rate_quota'],
            param_file={'sim': 'sim_params.json',
                        'net': 'network_params_spikingnet.json',
                        'env': 'env_params.json'}, 
            resolution=config['FIRINGMAP']['resolution']
        )

        for pop in config['FIRINGMAP']['cell_type']:
            error_block(
                'FIRINGMAP',
                repres_vis.plot_firing_maps,
                frm=config['FIRINGMAP']['format'], 
                save=config['FIRINGMAP']['save'], 
                plot_inds=config['FIRINGMAP']['plot_inds'], 
                pop_up=config['FIRINGMAP']['pop_up'], 
                show_obs=config['FIRINGMAP']['show_obstacle'], 
                cell_type=pop
            )

    if config['AVR_FR']["active"]:
        tr_times = pos_obj.get_times_from_pos_file()

        for pop in config['AVR_FR']['pop']:
            filename = f"{pop.lower()}-0.gdf"
            spk_obj = error_block(
                None,
                spk,
                data_path=sim_config['data_path'],
                filename=filename,
                fig_path=fig_p
            )
            error_block(
                'AVR_FR',
                spk_obj.plot_avg_fr,
                fig_filename=pop,
                tr_times=tr_times,
                frm=config['AVR_FR']['format']
            )            
    
    if config['ANIMATION']["active"]:
        animation = error_block(
            None,
            MA,
            path=sim_config['data_path'],
            flname_dict=config['ANIMATION']["flname"],
            fig_path=fig_p
        )
        error_block(
            'ANIMATION',
            animation.animate_tr_by_tr_loc,
            frame_dur=config['ANIMATION']["frame_dur"],
            trials=config['ANIMATION']["trials"],
            summary=config['ANIMATION']["summary"],
            dpi=config['ANIMATION']["dpi"]
        )

    if config['VEC_FIELD']["active"]:
        for pop in config['VEC_FIELD']['cell_type']:
            error_block(
                'VEC_FIELD',
                w_obj.vector_field_batch,
                fl_suffix=config['VEC_FIELD']['fl_suffix'],
                frm=config['VEC_FIELD']['frm'],
                cell_type=pop,
                border_flag=config['VEC_FIELD']['border_flag'],
                show_obs=config['VEC_FIELD']['show_obs'],
                title=config['VEC_FIELD']["title"]
            )

    if config['OCCUPANCY']['active']:
        error_block(
           'OCCUPANCY',
            pos_obj.plot_occupancy,
            start=config['OCCUPANCY']['start'],
            end=config['OCCUPANCY']['end'],
            buckets=config['OCCUPANCY']['buckets'],
            formats=config['OCCUPANCY']['formats'],
            show_obstacle=config['OCCUPANCY']['show_obstacle']
        )

    if config['INTERGOAL_OCC']['active']:
        error_block(
            'INTERGOAL_OCC',
            pos_obj.plot_intergoal_occupancy,
            start=config['INTERGOAL_OCC']["start"],
            end=config['INTERGOAL_OCC']["end"],
            buckets=config['INTERGOAL_OCC']["buckets"],
            formats=config['INTERGOAL_OCC']["formats"],
            show_obstacle=config['INTERGOAL_OCC']['show_obstacle']
        )

    if config['VEC_FIELD_STACK']['active']:
        for pop in config['VEC_FIELD_STACK']['cell_type']:
            error_block(
                'VEC_FIELD_STACK',
                w_obj.plot_vector_field_stack,
                fl_suffix=config['VEC_FIELD_STACK']['fl_suffix'],
                frm=config['VEC_FIELD_STACK']['frm'],
                plot_ind=config['VEC_FIELD_STACK']['plot_ind'],
                cell_type=pop,
                title=config['VEC_FIELD_STACK']['title']
            )

    #TODO: check, not working
    if config['VEC_FIELD_COMPLETE']['active']:
        error_block(
            'VEC_FIELD_COMPLETE', 
            w_obj.plot_vector_field_all, 
            fl_suffix=config['VEC_FIELD_COMPLETE']['fl_suffix'], 
            frm=config['VEC_FIELD_COMPLETE']['frm']
        )

    if config['WEIGHT_CHANGE']['active']:
        for pop in config['WEIGHT_CHANGE']['pop']:
            error_block(
                'WEIGHT_CHANGE',
                w_obj.delta_w_helper,
                n_t=config['WEIGHT_CHANGE']['n_t'],
                tr_list=config['WEIGHT_CHANGE']['tr_list'],
                pop=pop,
                plot_all=config['WEIGHT_CHANGE']['plot_all'],
                rotate_dir=config['WEIGHT_CHANGE']['rotate_dir'],
                calc_all_goals=config['WEIGHT_CHANGE']['calc_all_goals'],
                save_all_vecs=config['WEIGHT_CHANGE']['save_all_vecs']
            )
    
    if config['WEIGHT_CHANGE_ROTATED']['active']:
        for pop in config['WEIGHT_CHANGE_ROTATED']['pop']:
            error_block(
                'WEIGHT_CHANGE_ROTATED',
                w_obj.delta_w_helper,
                n_t=config['WEIGHT_CHANGE_ROTATED']['n_t'],
                tr_list=config['WEIGHT_CHANGE_ROTATED']['tr_list'],
                pop=pop,
                plot_all=config['WEIGHT_CHANGE_ROTATED']['plot_all'],
                rotate_dir=config['WEIGHT_CHANGE_ROTATED']['rotate_dir'],
                calc_all_goals=config['WEIGHT_CHANGE_ROTATED']['calc_all_goals'],
                save_all_vecs=config['WEIGHT_CHANGE_ROTATED']['save_all_vecs']
            )

    if config['DTW']['active']:
        error_block(
            'DTW',
            pos_obj.calc_DTW,
            trials=config['DTW']['trials'],
            w=config['DTW']['w'],
            formats=config['DTW']['formats'],
            show_obstacle=config['DTW']['show_obstacle'],
            legend_loc=config['DTW']['legend_loc']
        )

    if config['DTW_OPT']['active']:
        error_block(
            'DTW_OPT',
            pos_obj.calc_DTW_optimal,
            calc_all_goals=config['DTW_OPT']['calc_all_goals'],
            w=config['DTW_OPT']['w'],
            opt_path_size=config['DTW_OPT']['opt_path_size'],
            space=config['DTW_OPT']['space'],
            legend_loc=config['DTW_OPT']['legend_loc'],
            formats=config['DTW_OPT']['formats']
        )

    if config['PERFORMANCE']["active"]:
        error_block(
            'PERFORMANCE',
            beh_obj.plot_performance,
            perf_plots=config['PERFORMANCE']['perf_plots']
        )


if __name__ == "__main__":
    main() 
    