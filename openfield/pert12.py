# pert_list = {
#     "nwps['action']['orientation_sel_dic']['wexc']" : [47.0,56.0],
#     "nwps['place']['trg_conn_rnd']['dist']" : "'normal'"
# # "nwps['action']['orientation_sel_dic']['winh']" : [47.0,56.0]
# # TODO: Test combintion
# }

pert_list = {
    'network_params_spikingnet': {
        'border': {
            'cells_prop': {
                'max_fr': [100.0, 150.0, 250.0, 500.0, 1000.0]
            }
        }
    }
}

# pert_list = {
#     'network_params_spikingnet': {
#         'action': {
#             'orientation_sel_dic': {
#                 'wexc': [47.0, 48.0],
#                 "tau": [0.1, 0.2]
#             }
#         }
#     }
# }


start_seed = 5
end_seed = 9
limit_num_of_cores = None  # Set a value if the parallel computing should take less core than os.cpu_count()
num_cores_per_sim = 7
