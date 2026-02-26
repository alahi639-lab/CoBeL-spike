#!/bin/bash

set -euo pipefail

#source ~/.bashrc
#conda activate nesttest2  
#conda activate nest_env

CURRENT_DIR=$(dirname "$0")

RESET_PARAMS=false

if [ "$#" -ne 2 ]; then
    echo "Usage: $0 <start_seed> <end_seed>"
    exit 1
fi

start_seed=$1
end_seed=$2

read -p "Enter info (optional): " info

if [ -n "$info" ]; then
    python read_info.py "$info"
else
    python read_info.py
fi
    
    
for (( seed=start_seed; seed<=end_seed; seed++ )); do

    python simulation_files/trial_generator.py          


    echo "running simulation for seed $seed out of $end_seed"
    rm -rf ./of
    rm -f report_det.dat

    python simulation_files/update_random_seed.py "$seed" # Changing random seed for each trial
    python simulation_files/create_dirs.py           # Create the data directory    
    python simulation_files/create_grid_positions.py # Create place cells selectivity map
    python simulation_files/copy_par_files.py        # Copy parameter files to the simulation
                                    # output directory for later comparisons
    python actor_critic_network/network_runner.py
    python ../analysis/analysis_runner.py
    
done

if [ $RESET_PARAMS = "true" ]; then
    echo Reseting to original parameters...
    ./reset_params.sh
fi


rm -rf ./of
rm -f report_det.dat
