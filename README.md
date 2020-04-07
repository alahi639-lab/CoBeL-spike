**Goal**

We would like to develop a closed loop system, where we can establish a 
bidirectional connection between behavior and neuronal activity. There are
networks of spiking model neurons, which give rise to the neuronal activity.
The neuronal activity is translated into behavior in a given environment, which
updates the sensory input (e.g. agent's location) to the network.

**How to use:**

1- You should instructions from https://github.com/INM-6/closed-loop-learning-in-autonomous-agents
because this framework is being built on a previous work by Abigail Morrison's lab in
Research Center Juelich.

2- After compiling tools according to the above link, you should install the "openfield" environemnt.
To do this, you should execute the following commands in your terminal:

> cd <path_to_repo>/openfield

> pip install -e .

Make sure that you have activated the conda environment created in step 1.

3- You need to update gymz python package installed in step 1 to enable it so that it can deal with
environments that are not in gymz. To do that you need to download the updated version of 
gymz from https://github.com/mmohaghegh/python-gymz and run the following commands in
the terminal:

> cd <path_to_unzipped_gymz>

> pip install -e .

Alternative to step 3 you can go to the following path:

> cd <path_to_miniconda>/envs/clliaa/lib/python3.7/site-packages/gymz

open `gym_wrapper.py` and add an extra import in the beginning of the file:
`import gym_openfield`
