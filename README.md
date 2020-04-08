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
and 'activate' to this environment before continuing with step 2.

2- Download MUSIC API from https://github.com/INCF/MUSIC and install is by following
the instructions provided in the README file there.

3- Download NEST simulator from https://github.com/jakobj/nest-simulator/tree/project/closed-loop-learning
and install it by following instructions from https://nest-simulator.readthedocs.io/en/stable/installation/linux_install.html.
Make sure that you have all dependencies required installed (on top of the installation instruction webpage). 
In addition, you should make sure that the configuration options for installing NEST is set correctly.
This means that you need to make sure that NEST has automatically found the path
to the python in the environment you have just created (you can check it out after configuring NEST
with 'cmake'). Moreover, the NEST should be configured with MPI and the MUSIC you
installed in step 2.

4- Download and install MUSIC-adapters from https://github.com/mmohaghegh/music-adapters.
The installation instruction is in README.rst. Make sure that you have all dependencies
required installed (on top of the installation instruction).

5- Install the "openfield" environemnt. To do this, you should execute the
following commands in your terminal:

```bash
$ cd <path_to_repo>/openfield
$ pip install -e .
```

Make sure that you have activated the conda environment created in step 1.

6- You need to update gymz python package installed in step 1 to enable it so that it can deal with
environments that are not in gymz. To do that you need to download the updated version of 
gymz from https://github.com/mmohaghegh/python-gymz and run the following commands in
the terminal:

```bash
$ cd <path_to_unzipped_gymz>
$ pip install -e .
```
As an alternative to step 6, you can go to the following path:

```bash
$ cd <path_to_miniconda>/envs/clliaa/lib/python3.7/site-packages/gymz
```
open `gym_wrapper.py` and add an extra import in the beginning of the file:
`import gym_openfield`
