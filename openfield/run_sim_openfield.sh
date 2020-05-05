#!/bin/sh

rm -r ./mc
rm report_det.dat
gymz-controller gym openfield.json &
mpirun -np 5 music nest_openfield.music
# sleep 1m
python ../misc/analysis_test.py
