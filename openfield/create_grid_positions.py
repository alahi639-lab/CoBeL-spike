import numpy as np
import pylab as plt
import json

pos = []

for i, x in enumerate(np.linspace(-1.2, 1.2, 21)):
    for j, y in enumerate(np.linspace(1.2, -1.2, 21)):
        pos.append([x, y, 0.2, 0.2])

with open("grid_pos.json", "w+") as f:
    json.dump(pos, f)
