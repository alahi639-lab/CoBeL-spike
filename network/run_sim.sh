#!/bin/bash

CURRENT_DIR=$(dirname "$0")

RESET_PARAMS=false

#!/bin/bash


source ~/.bashrc
#conda activate nesttest2  
conda activate nest_env

if [ $1 -le $2 ]; then

    python trial_generator.py          


    echo "running simulation for trial $1 out of $2"
    rm -rf ./of
    rm -f report_det.dat

    python update_random_seed.py $1 # Changing random seed for each trial
    python create_dirs.py           # Create the data directory    
    python create_grid_positions.py # Create place cells selectivity map
    python copy_par_files.py        # Copy parameter files to the simulation
                                    # output directory for later comparisons
    python network_runner.py
    python ../analysis/analysis_runner.py
    
    ./run_sim.sh $(($1+1)) $2
fi

if [ $RESET_PARAMS = "true" ]; then
    echo Reseting to original parameters...
    ./reset_params.sh
fi


rm -rf ./of
rm -f report_det.dat
