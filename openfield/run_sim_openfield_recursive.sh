#!/bin/bash


CURRENT_DIR=$(dirname "$0")

# names of the dynamic parameter files to be used during the simulation
NET_PARAM_NAME="network_params_spikingnet.json"
SIM_PARAM_NAME="sim_params.json"
OPF_PARAM_NAME="openfield.json"

# names of the static parameter files used as a reference
ORIG_NET_PARAM_NAME="original_network_params_spikingnet.json"
ORIG_SIM_PARAM_NAME="original_sim_params.json"
ORIG_OPF_PARAM_NAME="original_openfield.json"

# activate python env and source nest vars keyword "source" cannot be used when running script with sh

PATHS_FILE=$CURRENT_DIR"/source_paths.sh"
ENV_PATH=$CURRENT_DIR"/../../packages/cobel/bin/activate"
VARS_PATH=$CURRENT_DIR"/../../packages/nest-simulator-2.20.0_install/bin/nest_vars.sh"

# test if the source_paths.sh exists in the same dir as this script
if [ -f $PATHS_FILE ]; then
    source $PATHS_FILE
# test if the enviornment exists and the nest_vars.sh exists then source them
elif [[ -f $ENV_PATH && -f $VARS_PATH ]]; then
    source $ENV_PATH
    source $VARS_PATH
else
    echo Could not find the enviornment or the nest vars, exiting...
    exit
fi

if [ $1 -le $2 ]; then

    echo "running simulation for trial $1 out of $2"
    rm -f grid_pos.json
    rm -rf ./of
    rm -f report_det.dat

    python update_random_seed.py $1 # Changing random seed for each trial
    python create_dirs.py           # Create the data directory    
    python update_music_file.py     # Make sure whether the updated parameters
                                    # are also updated in the music conf. file
    python create_grid_positions.py # Create place cells selectivity map
    python copy_par_files.py        # Copy parameter files to the simulation
                                    # output directory for later comparisons
    
    gymz-controller gym openfield.json &
    gym_pid=$(echo $!)
    mpirun --allow-run-as-root --hostfile hostfile -np 8 music nest_openfield.music
    # sleep 1m
    kill $gym_pid
    python ../analysis/analysis_test.py
#    python ../analysis_border/analysis_test.py    
    
    ./run_sim_openfield_recursive.sh $(($1+1)) $2
fi

rm -f grid_pos.json
rm -rf ./of
rm -f report_det.dat

# delete the just used parameter files
rm -v $CURRENT_DIR/$NET_PARAM_NAME $CURRENT_DIR/$SIM_PARAM_NAME $CURRENT_DIR/$OPF_PARAM_NAME

# if the original parameter files exist then copy them to the current folder else print an error and exit
if [ -f $CURRENT_DIR/original_params/$ORIG_NET_PARAM_NAME ]; then
    cp -v  $CURRENT_DIR/original_params/$ORIG_NET_PARAM_NAME $CURRENT_DIR/$NET_PARAM_NAME
else
    echo Could not find original network parameter file.
fi

if [ -f $CURRENT_DIR/original_params/$ORIG_NET_PARAM_NAME ]; then
    cp -v  $CURRENT_DIR/original_params/$ORIG_SIM_PARAM_NAME $CURRENT_DIR/$SIM_PARAM_NAME
else
    echo Could not find original simulation parameter file.
fi

if [ -f $CURRENT_DIR/original_params/$ORIG_NET_PARAM_NAME ]; then
    cp -v  $CURRENT_DIR/original_params/$ORIG_OPF_PARAM_NAME $CURRENT_DIR/$OPF_PARAM_NAME
else
    echo Could not find original openfield parameter file.
fi




