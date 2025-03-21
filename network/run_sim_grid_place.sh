#!/bin/bash

CURRENT_DIR=$(dirname "$0")

RESET_PARAMS=false

#!/bin/bash

# Activate the Conda environment
eval "$(conda shell.bash hook)"  # Load Conda into the current shell
conda activate nesttest          # Activate the "nesttest" environment


if [ $1 -le $2 ]; then

    #python3 trial_generator.py          


    echo "running simulation for trial $1 out of $2"
    rm -rf ./of
    rm -f report_det.dat

    #python3 update_random_seed.py $1 # Changing random seed for each trial
    python3 create_dirs_grid_place.py           # Create the data directory    
    #python3 create_grid_positions.py # Create place cells selectivity map
    #python3 copy_par_files.py        # Copy parameter files to the simulation
                                    # output directory for later comparisons
    python3 network_runner_grid_place.py
    #python3 ../analysis/analysis_runner.py
    
    ./run_sim_grid_place.sh $(($1+1)) $2
fi

if [ $RESET_PARAMS = "true" ]; then
    echo Reseting to original parameters...
    ./reset_params.sh
fi


rm -rf ./of
rm -f report_det.dat
