**Goal**

We would like to develop a closed loop system, where we can establish a 
bidirectional connection between behavior and neuronal activity. There are
networks of spiking model neurons, which give rise to the neuronal activity.
The neuronal activity is translated into behavior in a given environment, which
updates the sensory input (e.g. agent's location) to the network.

**How to use**

1- Create a conda environment using the `environment.yml`:
```bash
$ conda env create --file <path_to_repo>/environment.yml
```
and `activate` to this environment before continuing with step 2:
```bash
$ conda activate cobel-spike
```

2- Download MUSIC API from https://github.com/INCF/MUSIC and install is by following
the instructions provided in the README file there.

3- Download NEST simulator from https://github.com/nest/nest-simulator/releases/ 
and install it by following instructions from https://nest-simulator.readthedocs.io/en/stable/installation/linux_install.html.
CoBeL-spike works with NEST versions <= 2.20.
Make sure that you have all dependencies required installed (on top of the installation instruction webpage). 
In addition, you should make sure that the configuration options for installing NEST is set correctly.
This means that you need to make sure that NEST has automatically found the path
to the python in the environment you have just created (you can check it out after configuring NEST
with `cmake`). 

Moreover, the NEST should be configured with MPI and the MUSIC you installed in step 2. Go to the following link 
https://nest-simulator.readthedocs.io/en/stable/installation/install_options.html
And look for how to connect NEST with MPI and MUSIC.
`cmake` is required to do this configuration. In the build directory run `cmake`
with the confiuration options as per instruction.
The following syntax can be used as an example:
```bash
$ cmake -DCMAKE_INSTALL_PREFIX:PATH=</install/path> </path/to/NEST/src> -Dwith-mpi=ON -Dwith-music=</path/to/MUSIC_install_dir>
```
Then compile and install NEST as per instruction.

4- Download and install MUSIC-adapters from https://github.com/mmohaghegh/music-adapters.
The installation instruction is in README.rst. Make sure that you have all dependencies
required installed (you will find them on top of the installation instruction page).

5- Install the "openfield" environemnt. To do this, you should execute the
following commands in your terminal:

```bash
$ cd <path_to_repo>/gym_env/gym-openfield
$ pip install -e .
```

Make sure that you have activated the conda environment created in step 1.

6- You need to update gymz python package installed in step 1 to enable it so that it can deal with
environments that are not by default in openAIgym. To do so you need to download the updated version of 
gymz from https://github.com/mmohaghegh/python-gymz and run the following commands in
the terminal:

```bash
$ cd <path_to_unzipped_gymz>
$ pip install -e .
```
As an alternative to step 6, you can go to the following path:

```bash
$ cd <path_to_miniconda>/envs/cobel-spike/lib/python3.7/site-packages/gymz
```
open `gym_wrapper.py` and add an extra import in the beginning of the file:
`import gym_openfield`

7- Path variables for NEST are already set in `nest_vars.sh` in
`<path/to/NEST_install dir>/bin`. You need to set the path variables for MUSIC 
and MUSIC-adapters as well. One option is to edit `nest_vars.sh` file and add
these paths in there. For example*:

```bash
    #!/bin/sh
    
    # Activating the related conda environment
    #/home/nest/miniconda3/bin/conda init
    #exec bash
    conda activate cobel-spike
    
    # NEST is installed here. When you relocate NEST, change this variable.
    export NEST_INSTALL_DIR=<path/to/NEST_install_dir>
    
    # MUSIC is installed here.
    export MUSIC_INSTALL_DIR=<path/to/MUSIC_install_dir>
    
    # MUSIC adapters installed here.
    export MUSIC_AD_INSTALL_DIR=<path/to/MUSIC-ADAPTERS_install_dir>
    
    # NEST finds standard *.sli files $NEST_DATA_DIR/sli
    export NEST_DATA_DIR=$NEST_INSTALL_DIR/share/nest
    
    # NEST finds help files $NEST_DOC_DIR/help
    export NEST_DOC_DIR=$NEST_INSTALL_DIR/share/doc/nest
    
    # The path where NEST looks for user modules.
    export NEST_MODULE_PATH=$NEST_INSTALL_DIR/lib/nest
    
    # The path where the PyNEST bindings are installed.
    export NEST_PYTHON_PREFIX=$NEST_INSTALL_DIR/lib/python3.7/site-packages
    
    # The path where python-music bindings are installed.
    export MUSIC_PYTHON=$MUSIC_INSTALL_DIR/lib/python3.7/site-packages
    
    export PYTHONPATH=$NEST_PYTHON_PREFIX:$MUSIC_PYTHON:$PYTHONPATH
    
    export LD_LIBRARY_PATH=$MUSIC_INSTALL_DIR/lib:$MUSIC_AD_INSTALL_DIR/lib
    
    # Make nest / sli /... executables visible.
    export PATH=$NEST_INSTALL_DIR/bin:$MUSIC_INSTALL_DIR/bin:$MUSIC_AD_INSTALL_DIR/bin:$PATH
```

8- Finally, you should execute `nest_vars.sh`:
```bash
$ source <path/to/NEST_install_dir>/bin/nest_vars.sh
```

9- To run the simulation:
```bash
$ <path_to_repo>/openfield/run_sim_openfield_recursive.sh <first_rng_seed_number> <last_rng_seed_number>
```
This shell script receives first and last random number generators (rngs) as input
arguments and run the simulation for all rngs between these two (including the two).
With this random numbers generated in nest will be different from one to the other,
 which can mimic e.g. variability across different agents.

\* Note that you should also activate the conda environment (`conda activate cobel-spike`).
Similar to the example above, one can add this environment activation command to the
`nest_vars.sh`, so that executing this file is sufficient for having all packages
ready for running the simulation.

**Note on how to clone a project from Git: Copy the http from Git and go to the desired folder in terminal. Then use-
```bash
$ git clone <http>
```
If required, provide the Git username and password.
