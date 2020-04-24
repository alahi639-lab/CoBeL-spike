#!/bin/sh

rm -r ./mc
gymz-controller gym openfield.json &
mpirun -np 5 music nest_openfield.music
