#!/bin/bash

CURRENT_DIR=$(dirname "$0")

RESET_PARAMS=false
SKIP_TRIAL_GEN=false

# Parse the two integers
SEED1=$1
SEED2=$2
shift 2

# Parse optional flags
while [[ "$#" -gt 0 ]]; do
    case $1 in
        --skip-trial-gen) SKIP_TRIAL_GEN=true ;;
        --reset-params) RESET_PARAMS=true ;;
        *) echo "Unknown parameter passed: $1"; exit 1 ;;
    esac
    shift
done

# names of the dynamic parameter files to be used during the simulation
NET_PARAM_NAME="network_params_spikingnet.json"
SIM_PARAM_NAME="sim_params.json"
ENV_PARAM_NAME="env_params.json"
MUS_PARAM_NAME="nest_openfield.music"
ANALYSIS_CONFIG_NAME="analysis_config.json"

# names of the static parameter files used as a reference
ORIG_NET_PARAM_NAME="original_network_params_spikingnet.json"
ORIG_SIM_PARAM_NAME="original_sim_params.json"
ORIG_ENV_PARAM_NAME="original_env_params.json"
ORIG_MUS_PARAM_NAME="original_nest_openfield.music"
ORIG_ANALYSIS_CONFIG_NAME="original_analysis_config.json"

# activate python env and source nest vars keyword "source" cannot be used when running script with sh
PATHS_FILE=$CURRENT_DIR"/source_paths.sh"
ENV_PATH=$CURRENT_DIR"/../../packages/cobel/bin/activate"
VARS_PATH=$CURRENT_DIR"/../../packages/nest-simulator-2.20.0_install/bin/nest_vars.sh"


# test if the script is being run in a docker container
# test if the source_paths.sh exists in the same dir as this script
echo Looking for python enviornment and nest vars in the default locations
if [ -f $PATHS_FILE ]; then
    source $PATHS_FILE
# test if the enviornment exists and the nest_vars.sh exists then source them
elif [[ -f $ENV_PATH && -f $VARS_PATH ]]; then
    source $ENV_PATH
    source $VARS_PATH
else
    echo Could not find the enviornment or the nest vars in default locations.
    echo Assuming they are allready activated and continuing...
fi

# if the parameter files do not exist then copy to original parameters
if [ ! -f $CURRENT_DIR/$NET_PARAM_NAME ]; then
    echo -e '\033[0;33mNo network parameter file found. Copying original...\033[0m'
    cp original_params/$ORIG_NET_PARAM_NAME $CURRENT_DIR/$NET_PARAM_NAME 
fi

if [ ! -f $CURRENT_DIR/$SIM_PARAM_NAME ]; then
    echo -e '\033[0;33mNo simulation parameter file found. Copying original...\033[0m'
    cp original_params/$ORIG_SIM_PARAM_NAME $CURRENT_DIR/$SIM_PARAM_NAME 
fi

if [ ! -f $CURRENT_DIR/$ENV_PARAM_NAME ]; then
    echo -e '\033[0;33mNo environment parameter file found. Copying original...\033[0m'
    cp original_params/$ORIG_ENV_PARAM_NAME $CURRENT_DIR/$ENV_PARAM_NAME 
fi

if [ ! -f $CURRENT_DIR/$MUS_PARAM_NAME ]; then
    echo -e '\033[0;33mNo music config file found. Copying original...\033[0m'
    cp original_params/$ORIG_MUS_PARAM_NAME $CURRENT_DIR/$MUS_PARAM_NAME 
fi

if [ ! -f $CURRENT_DIR/$ANALYSIS_CONFIG_NAME ]; then
    echo -e '\033[0;33mNo analysis config file found. Copying original...\033[0m'
    cp original_params/$ORIG_ANALYSIS_CONFIG_NAME $CURRENT_DIR/$ANALYSIS_CONFIG_NAME
fi



if [ $SEED1 -le $SEED2 ]; then

    if [ "$SKIP_TRIAL_GEN" = false ]; then
        python trial_generator.py
    fi

    python update_music_file.py     # Make sure whether the updated parameters
                                    # are also updated in the music conf. file
                                    
    ports="$(grep -Eo '[0-9]{1,}' hostfile)" # There is only one number in the hostfile, so this 
                                             # regex should always retrieve the correct number of ports
    echo "running simulation for trial $SEED1 out of $SEED2"
    rm -f grid_pos.json
    rm -rf ./of
    rm -f report_det.dat

    python update_random_seed.py $SEED1 # Changing random seed for each trial
    python create_dirs.py           # Create the data directory    
    python create_grid_positions.py # Create place cells selectivity map
    python copy_par_files.py        # Copy parameter files to the simulation
                                    # output directory for later comparisons
    
    
    gymz-controller gym env_params.json &
    gym_pid=$(echo $!)
    mpirun --hostfile hostfile -np $ports music nest_openfield.music
    # sleep 1m
    kill $gym_pid
    python ../analysis/analysis_runner.py
    
    ./run_sim_openfield_recursive.sh $(($SEED1+1)) $SEED2
fi

if [ $RESET_PARAMS = "true" ]; then
    echo Reseting to original parameters...
    ./reset_params.sh
fi

rm -f grid_pos.json
rm -rf ./of
rm -f report_det.dat
