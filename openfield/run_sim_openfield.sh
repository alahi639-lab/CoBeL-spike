#!/bin/sh

rm -r ./mc
gymz-controller gym openfield.json &
mpirun -np 6 music nest_openfield.music
