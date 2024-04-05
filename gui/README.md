# How to Run PyQT apps in Docker
- Follow installation instructions for Docker in the README
- Install XQuartz (on Mac) or Xming (on Windows)
- Further instructions are for Mac:
  - Connect XQuartz to Docker on Mac:
    - In XQuartz, go to Preferences > Security and check "Allow connections from network clients"
    - restart XQuartz
  - Make sure, the docker file includes python3-pyqt5 at the end of line 8, so that it is available in the container
  - Build the docker container:
    - docker build -t cobel-spike -f install/Dockerfile .
  - Get IP address of Mac: ipconfig getifaddr en0
    - 192.168.178.21:0 
  - Allow connections from the local machine to the X server: xhost + <your-mac-ip>
    - xhost + 192.168.178.21
  - Run the container with the following command to link the display and mount the project folder:

docker run -it \
  -e DISPLAY=192.168.178.21:0 \
  -v /tmp/.X11-unix:/tmp/.X11-unix \
  -v /Users/hannesehringfeld/SSD/Uni/Master/SS24/Studienprojekt/cobel-spike/:/cobel-spike \
  --name=cobel-spike-container cobel-spike /bin/bash


  - To fix libGL error: export LIBGL_ALWAYS_INDIRECT=1
-  - Restart the container:
    - docker start -ai cobel-spike-container
 


## Todos: 

## run the simulation
$ cd <path_to_repo>/openfield
$ ./run_sim_openfield_recursive.sh <first_rng_seed_number> <last_rng_seed_number>