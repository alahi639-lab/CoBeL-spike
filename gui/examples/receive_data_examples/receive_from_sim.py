#!/usr/bin/python
import nest

N = 40


music_in = nest.Create("music_event_in_proxy", N) # , params = {'port_name': 'p_in_animation'}
print(music_in)

for i, n in enumerate(music_in):
    nest.SetStatus([n], {'music_channel': i})

nest.SetAcceptableLatency('p_in_animation', 2.0)

parrots = nest.Create("parrot_neuron", N)

sdetector = nest.Create("spike_detector")
nest.SetStatus(sdetector, {"withgid": True, "withtime": True})

nest.Connect(music_in, parrots, 'one_to_one', {"weight":1.0, "delay": 2})
nest.Connect(parrots, sdetector)

nest.Simulate(10.0)
dSD = nest.GetStatus(sdetector,keys="events")[0]
print("HELLO WORLD")
print(dSD)
exit()
