#!/usr/bin/python
import nest

music_in_continuous = nest.Create('music_cont_in_proxy', 2, params =  {'port_name' : 'p_in_continuous'})

# for i, n in enumerate(music_in_continuous):
#     nest.SetStatus([n], {'music_channel': i})

time=0
while time < 1000:
    print("test1")
    nest.Simulate(10.0)
    print("test3")
    # data = nest.GetStatus(music_in_continuous, 'data')
    # print(f"time: {time}, data: {data}")
    time += 10