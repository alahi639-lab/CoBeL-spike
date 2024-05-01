#!/usr/bin/python
import nest

nest.SetKernelStatus({"overwrite_files": True})

music_in = nest.Create("music_event_in_proxy", 2,
    params = {'port_name': 'p_in'})

for i, n in enumerate(music_in):
    nest.SetStatus([n], {'music_channel': i})

nest.SetAcceptableLatency('p_in', 2.0)

# spikedetector = nest.Create("spike_detector",
#                 params={"withgid": True, "withtime": True})

# nest.Connect(music_in, spikedetector)



parrots = nest.Create("parrot_neuron", 2)

sdetector = nest.Create("spike_detector")
nest.SetStatus(sdetector, {"withgid": True, "withtime": True, "to_file": True,
    "label": "receive", "file_extension": "spikes"})

nest.Connect(music_in, parrots, 'one_to_one', {"weight":1.0, "delay": 2})
nest.Connect(parrots, sdetector)



time=0
while time < 1000:
    nest.Simulate(10.0)
    dSD = nest.GetStatus(sdetector,keys="events")[0]
    evs = dSD["senders"]
    ts = dSD["times"]
    # data = nest.GetStatus(music_in, 'data')
    if len(ts) > 0:
        # print(f"sender:{evs[-1]}, ts: {ts[-1]}")
        print(dSD)
        pass
    time += 10