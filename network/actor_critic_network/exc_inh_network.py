import nest
import numpy as np
import os

def internal_connections_map(net_dict, layer_l2, layer_l2_inh, data_path):
    """
    Creates and connects recorders for the excitatory layer_l2 and inhibitory
    layer layer_l2_inh

    Parameters
    ----------
    net_dict : dict
        DESCRIPTION.
    layer_l2 : dict
        DESCRIPTION.
    layer_l2_inh : dict
        DESCRIPTION.
    data_path : str
        DESCRIPTION.

    Returns
    -------
    None.

    """
    REE = net_dict['layer2']['conn_dict_EE']['mask']['circular']['radius'] 
    REE *=net_dict['layer2']['conn_dict_EE']['radii_Coef'] 
    radii = np.linspace(0.1,REE ,5)


    AV_N_EE_at_r = np.zeros(len(radii))
    AV_W_EE_at_r = np.zeros(len(radii))
    AV_N_IE_at_r = np.zeros(len(radii))
    AV_W_IE_at_r = np.zeros(len(radii))
    AV_N_EI_at_r = np.zeros(len(radii))
    AV_W_EI_at_r = np.zeros(len(radii))
    AV_N_II_at_r = np.zeros(len(radii))
    AV_W_II_at_r = np.zeros(len(radii))
    mask_obj_at_center = nest.CreateMask(masktype="circular",specs = {"radius": 0.1} )
    source_center=nest.SelectNodesByMask(layer_l2,[0.0,0.0], mask_obj= mask_obj_at_center)
    source_center_inh=nest.SelectNodesByMask(layer_l2_inh,[0.0,0.0], mask_obj= mask_obj_at_center)

    # Loop over each radius to create spike recorders and multimeters dynamically
    for i, radius in enumerate(radii, start=1):
        # Calculate inner and outer radii
        inner_radius = radius
        outer_radius = inner_radius + 0.1

        # Format indices for filenames and object names (e.g., 01, 02, etc.)
        index_str = f"{i:02d}"

        # Spike recorder for excitatory neurons
        spike_file_exc = os.path.join(data_path, f"Exc{index_str}")
        p_dic_exc_spike = {'record_to': 'ascii', 'label': spike_file_exc}
        rec_exc = nest.Create('spike_recorder', params=p_dic_exc_spike,
                            positions=nest.spatial.grid(shape=[1, 1]))
        
        locals()[f"rec_exc_{index_str}"] = rec_exc  # Unique name for each spike recorder

        cdict_exc = {'rule': 'pairwise_bernoulli',
                    'p': 1.0,
                    'use_on_source': True,
                    'mask': {"doughnut": {"inner_radius": inner_radius, "outer_radius": outer_radius}}}

        nest.Connect(layer_l2, rec_exc, cdict_exc)

        
        mask_obj_at_r= nest.CreateMask(masktype="doughnut",specs = {"inner_radius": inner_radius, "outer_radius": outer_radius} )

        target_radi_r = nest.SelectNodesByMask(layer_l2,[0.0,0.0], mask_obj=mask_obj_at_r)
        target_radi_r_inh= nest.SelectNodesByMask(layer_l2_inh,[0.0,0.0], mask_obj=mask_obj_at_r)

        connections_center_to_r = nest.GetConnections(source_center , target_radi_r )
        conn_info = nest.GetStatus(connections_center_to_r)
        weights_ee_center_to_r= [nest.GetStatus(conn, 'weight')[0] for conn in connections_center_to_r]
        AV_W_EE_at_r[i-1] = sum(weights_ee_center_to_r) / len(weights_ee_center_to_r) if weights_ee_center_to_r else 0
        AV_N_EE_at_r[i-1] = len(weights_ee_center_to_r) / len(source_center)
        
        connections_center_to_r = nest.GetConnections(source_center , target_radi_r_inh )
        conn_info = nest.GetStatus(connections_center_to_r)
        weights_ie_center_to_r= [nest.GetStatus(conn, 'weight')[0] for conn in connections_center_to_r]
        AV_W_IE_at_r[i-1] = sum(weights_ie_center_to_r) / len(weights_ie_center_to_r) if weights_ie_center_to_r else 0
        AV_N_IE_at_r[i-1] = len(weights_ie_center_to_r) / len(source_center)
            
        connections_center_to_r = nest.GetConnections(source_center_inh , target_radi_r )
        conn_info = nest.GetStatus(connections_center_to_r)
        weights_ei_center_to_r= [nest.GetStatus(conn, 'weight')[0] for conn in connections_center_to_r]
        AV_W_EI_at_r[i-1] = sum(weights_ei_center_to_r) / len(weights_ei_center_to_r) if weights_ei_center_to_r else 0
        AV_N_EI_at_r[i-1] = len(weights_ei_center_to_r) / len(source_center_inh)

        connections_center_to_r = nest.GetConnections(source_center_inh , target_radi_r_inh )
        conn_info = nest.GetStatus(connections_center_to_r)
        weights_ii_center_to_r= [nest.GetStatus(conn, 'weight')[0] for conn in connections_center_to_r]
        AV_W_II_at_r[i-1] = sum(weights_ii_center_to_r) / len(weights_ii_center_to_r) if weights_ii_center_to_r else 0
        AV_N_II_at_r[i-1] = len(weights_ii_center_to_r) / len(source_center_inh)


        # Multimeter for excitatory neurons
        multimeter_file_exc = os.path.join(data_path, f"multimeter_Exc{index_str}")
        p_dic_exc_mm = {'record_to': 'ascii', 'label': multimeter_file_exc, 'record_from': ['V_m', 'g_ex', 'g_in']}
        mm_exc = nest.Create('multimeter', params=p_dic_exc_mm,
                            positions=nest.spatial.grid(shape=[1, 1]))
        
        locals()[f"mm_exc_{index_str}"] = mm_exc  # Unique name for each multimeter
        cdict_exc = {'rule': 'pairwise_bernoulli',
                    'p': 1.0,
                    'mask': {"doughnut": {"inner_radius": inner_radius, "outer_radius": outer_radius}}}
        nest.Connect(mm_exc, layer_l2, cdict_exc)

        # Spike recorder for inhibitory neurons
        spike_file_inh = os.path.join(data_path, f"Inh{index_str}")
        p_dic_inh_spike = {'record_to': 'ascii', 'label': spike_file_inh}
        rec_inh = nest.Create('spike_recorder', params=p_dic_inh_spike,
                            positions=nest.spatial.grid(shape=[1, 1]))
        
        locals()[f"rec_inh_{index_str}"] = rec_inh  # Unique name for each spike recorder

        cdict_inh = {'rule': 'pairwise_bernoulli',
                    'p': 1.0,
                    'use_on_source': True,
                    'mask': {"doughnut": {"inner_radius": inner_radius, "outer_radius": outer_radius}}}

        nest.Connect(layer_l2_inh, rec_inh, cdict_inh)

        # Multimeter for inhibitory neurons
        multimeter_file_inh = os.path.join(data_path, f"multimeter_Inh{index_str}")
        p_dic_inh_mm = {'record_to': 'ascii', 'label': multimeter_file_inh, 'record_from': ['V_m', 'g_ex', 'g_in']}
        mm_inh = nest.Create('multimeter', params=p_dic_inh_mm,
                            positions=nest.spatial.grid(shape=[1, 1]))
        
        locals()[f"mm_inh_{index_str}"] = mm_inh  # Unique name for each multimeter
        cdict_inh = {'rule': 'pairwise_bernoulli',
            'p': 1.0,
            'mask': {"doughnut": {"inner_radius": inner_radius, "outer_radius": outer_radius}}}
        nest.Connect(mm_inh, layer_l2_inh, cdict_inh)
        

def connect_exc_inh_network(net_dict, pop_dict, balanced_condition=False):
    """
    Creates excitatory - inhibitory connectivity map:
        E-E, E-I, I-E, I-I

    Parameters
    ----------
    net_dict : dict
        DESCRIPTION.
    pop_dict : dict
        DESCRIPTION.
    balanced_condition : TYPE, optional
        DESCRIPTION. The default is False.

    Returns
    -------
    None.

    """
    pop = 'layer2'
    layer_l2 = pop_dict['layer2']['ids']
    layer_l2_inh = pop_dict['layer2_inh']['ids']
    
    WEE = net_dict[pop]['conn_dict_EE']['weights'] #60.0 #30.0
    REE = net_dict[pop]['conn_dict_EE']['mask']['circular']['radius'] #0.2
    WEI = net_dict['layer2_inh']['conn_dict_EI']['weights'] #-30.0
    RIE = net_dict[pop]['conn_dict_IE']['mask']['circular']['radius'] #0.2
    WIE= net_dict[pop]['conn_dict_IE']['weights'] #40.0
    
    radii_Coef = net_dict['layer2']['conn_dict_EE']['radii_Coef']
    weight_Coef = net_dict['layer2']['conn_dict_EE']['weight_Coef']
    
    if balanced_condition:
        REI = net_dict['layer2_inh']['conn_dict_EI']['mask']['circular']['radius'] #0.4
        WII = WEI
        RII = np.sqrt((WEI * WIE *  pow( REI ,2) * pow(RIE ,2)) / ( WII*WEE* pow(REE,2)))
        conn_dict_II = {'connection_type': 'divergent',
                 'kernel': {'gaussian':{'p_center': 1.,'sigma': 0.2}},
                 'mask': {'circular': {'radius': RII}},
                 'allow_autapses': False,'synapse_model':"static_synapse",
                 'weights':WII}
    else:
        conn_dict_II = net_dict['layer2_inh']['conn_dict_II']
    
    
    
    # Changing the parameters of the STDP Model if needed
    #nest.CopyModel(net_dict[pop]['conn_dict_EE']['synapse_model'], 'custom_stdp_synapse_L2', net_dict[pop]["syn_params_internal_STDP"])
    
   # net_dict[pop]['conn_dict_EE']['synapse_model'] = 'custom_stdp_synapse_L2'
   
    #EXC to EXC
    conn_dict_EE = net_dict[pop]['conn_dict_EE']
    conn_dict_IE = net_dict[pop]['conn_dict_IE']
    cdictEE ={'rule': 'pairwise_bernoulli',
            'p': nest.spatial_distributions.gaussian(nest.spatial.distance, std=conn_dict_EE['kernel']['gaussian']['sigma']),
            'mask': {'circular': {'radius': conn_dict_EE['mask']['circular']['radius'] *radii_Coef}},
            "allow_autapses": False
            }
    if conn_dict_EE["weights"]["spatial"]:
        syndictEE = {'synapse_model':conn_dict_EE['synapse_model'] ,
                 'weight': conn_dict_EE["weights"]["gaussian"]["p_center"]*nest.spatial_distributions.gaussian(nest.spatial.distance, mean=0.0, std=conn_dict_EE["weights"]["gaussian"]["sigma"])}
    else:
        syndictEE = {'synapse_model':conn_dict_EE['synapse_model'] ,
                 'weight':  nest.random.normal( mean=conn_dict_EE["weights"]["mean"]*weight_Coef, std=conn_dict_EE["weights"]["std"])}  
    #nest.spatial_distributions.gaussian(nest.spatial.distance, mean=conn_dict_EE["weights"]["gaussian"]["p_center"], std=conn_dict_EE["weights"]["gaussian"]["sigma"]


    cdictIE ={'rule': 'pairwise_bernoulli',
            'p': nest.spatial_distributions.gaussian(nest.spatial.distance, std=conn_dict_IE['kernel']['gaussian']['sigma']),
            'mask': {'circular': {'radius': conn_dict_IE['mask']['circular']['radius']*radii_Coef}},
            "allow_autapses": False
            }
    if conn_dict_IE["weights"]["spatial"]:
        syndictIE = {'synapse_model':conn_dict_IE['synapse_model'] ,
                 'weight':  conn_dict_IE["weights"]["gaussian"]["p_center"]*nest.spatial_distributions.gaussian(nest.spatial.distance, mean=0.0, std=conn_dict_IE["weights"]["gaussian"]["sigma"])}
    else:
        syndictIE = {'synapse_model':conn_dict_IE['synapse_model'] ,
                 'weight':  nest.random.normal( mean=conn_dict_IE["weights"]["mean"]*weight_Coef, std=conn_dict_IE["weights"]["std"])}             
    print("%%%%%%%%  layer2 connecting to layer2 %%%%%%%%")
    nest.Connect(layer_l2, layer_l2, cdictEE ,syndictEE )

    connections = nest.GetConnections(layer_l2, layer_l2)
    weights = nest.GetStatus(connections, keys='weight')
   

    #EXC to INH
    conn_dict_IE = net_dict[pop]['conn_dict_IE']

    print("%%%%%%%%  layer2 connecting to layer2_inh %%%%%%%%")
    nest.Connect(layer_l2,layer_l2_inh,cdictIE , syndictIE )           
    #INH to EXC

    net_dict['layer2_inh']['conn_dict_II']["mask"]["doughnut"]["outer_radius"] *= radii_Coef
    net_dict['layer2_inh']['conn_dict_EI']["mask"]["doughnut"]["outer_radius"] *= radii_Coef

    conn_dict_II = net_dict['layer2_inh']['conn_dict_II']
    conn_dict_EI = net_dict['layer2_inh']['conn_dict_EI']


    cdictII ={'rule': 'pairwise_bernoulli',
            'p': nest.spatial_distributions.gaussian(nest.spatial.distance, std=conn_dict_II['kernel']['gaussian']['sigma']),
            'mask': conn_dict_II["mask"],
            "allow_autapses": False
            }
    if conn_dict_II["weights"]["spatial"]:
        syndictII = {'synapse_model':conn_dict_II['synapse_model'] ,
                 'weight': conn_dict_II["weights"]["gaussian"]["p_center"]*nest.spatial_distributions.gaussian(nest.spatial.distance, mean=0.0, std=conn_dict_II["weights"]["gaussian"]["sigma"])} 
    else:
        syndictII = {'synapse_model':conn_dict_II['synapse_model'] ,
                 'weight':  nest.random.normal( mean=conn_dict_II["weights"]["mean"]*weight_Coef, std=conn_dict_II["weights"]["std"])}


    cdictEI ={'rule': 'pairwise_bernoulli',
            'p': nest.spatial_distributions.gaussian(nest.spatial.distance, std=conn_dict_EI['kernel']['gaussian']['sigma']),
            'mask': conn_dict_EI["mask"],
            "allow_autapses": False
            }
    if conn_dict_EI["weights"]["spatial"]:
        syndictEI = {'synapse_model':conn_dict_EI['synapse_model'] ,
                 'weight': conn_dict_EI["weights"]["gaussian"]["p_center"]*nest.spatial_distributions.gaussian(nest.spatial.distance, mean=0.0, std=conn_dict_EI["weights"]["gaussian"]["sigma"]) }
    else:
        syndictEI = {'synapse_model':conn_dict_EI['synapse_model'] ,
                 'weight':  nest.random.normal( mean=conn_dict_EI["weights"]["mean"]*weight_Coef, std=conn_dict_EI["weights"]["std"])}


    print("%%%%%%%%  layer2_inh connecting to layer2 %%%%%%%%")
    nest.Connect(layer_l2_inh,layer_l2,cdictEI , syndictEI )    
    #INH-INH
    print("%%%%%%%%  layer2_inh connecting to layer2_inh %%%%%%%%")
    nest.Connect(layer_l2_inh,layer_l2_inh,cdictII , syndictII )
    