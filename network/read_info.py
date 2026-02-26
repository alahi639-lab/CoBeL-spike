import sys
import json

info = sys.argv[1] if len(sys.argv) > 1 else None

with open('sim_params.json', 'r') as fl:
    sim_dict = json.load(fl)

sim_dict["sim_info"] = info

with open('sim_params.json', 'w') as fl:
    json.dump(sim_dict, fl, indent=2)
