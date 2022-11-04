import unittest
import json
from openfield.pertubation import Pert


class TestPert(unittest.TestCase):
    def setUp(self):
        with open('network_params_spikingnet.json', 'r') as fl:
            self.network_params_spikingnet = json.load(fl)

        with open('openfield.json', 'r') as fl:
            self.openfield = json.load(fl)

        with open('sim_params.json', 'r') as fl:
            self.sim_params = json.load(fl)

        with open('nest_openfield.music', 'r') as fl:
            self.nest_openfield_music = fl.readlines()

    def test_loads_single_instance(self):
        pert_list = {
            'network_params_spikingnet': {
                'action': {
                    'orientation_sel_dic': {
                        'wexc': 47.0
                    }
                }
            }
        }
        pert = Pert(self.network_params_spikingnet, self.openfield, self.sim_params, self.nest_openfield_music,
                    pert_list)
        pert.iterate_pert_list()
        self.assertEqual(self.network_params_spikingnet.get('action').get('orientation_sel_dic').get('wexc'), 47.0)
        self.assertEqual(pert.pert_keys, [])
        self.assertEqual(pert.pert_values, [])

    def test_loads_pert_instance(self):
        pert_list = {
            'network_params_spikingnet': {
                'action': {
                    'orientation_sel_dic': {
                        'wexc': [46.0, 48.0, 49.0],
                        "tau": [0.1, 0.2]
                    }
                }
            }
        }
        pert = Pert(self.network_params_spikingnet, self.openfield, self.sim_params, self.nest_openfield_music,
                    pert_list)
        pert.iterate_pert_list()
        # self.assertEqual(self.network_params_spikingnet.get('action').get('orientation_sel_dic').get('wexc'), 50.0)
        self.assertEqual(pert.pert_keys[0], ['network_params_spikingnet', 'action', 'orientation_sel_dic', 'wexc'])
        self.assertEqual(pert.pert_values[0], [46.0, 48.0, 49.0])
        if hasattr(pert, 'combinations'):
            print(pert.combinations)


if __name__ == '__main__':
    unittest.main()
