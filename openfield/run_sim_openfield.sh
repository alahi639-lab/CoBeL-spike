#!/bin/sh

rm -r ./of
rm report_det.dat
gymz-controller gym openfield.json &
gym_pid=$(echo $!)
mpirun -np 7 music nest_openfield.music
# sleep 1m
kill $gym_pid
python ../misc/analysis_test.py
