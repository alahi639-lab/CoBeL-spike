import nest 
import numpy as np

class Environment:

    def __init__(self, env_dict, net_dict, pop_dict):

        self.env_dict = env_dict
        self.sim_env = env_dict['sim_env']
        self.net_dict = net_dict
        self.pop_dict = pop_dict

    def assign_border_firing_field_tmaze(self):
        
        width = self.net_dict["border"]["cells_prop"]["width"]
        border_locs = nest.GetPosition(self.pop_dict['border']['ids'])
        border_ids = self.pop_dict['border']['ids'].tolist()
    
        sim_env = self.env_dict["sim_env"]
        env = self.env_dict["environment"][sim_env]
    
        xmin = env["xmin_position"]
        xmax = env["xmax_position"]
        ymin = env["ymin_position"]
        ymax = env["ymax_position"]
    
        corridor_width = env["corridor_width"]
        goal_arm_height = env["goal_arm_width"]   # vertical size
    
        cxmin = -corridor_width / 2
        cxmax =  corridor_width / 2
    
        arm_bottom_y = ymax - goal_arm_height
    
        self.borders_box = []
    
        for i in range(len(border_ids)):
            x, y = border_locs[i]
    
            x_min, x_max, y_min, y_max = None, None, None, None
    
            # ───────── Corridor walls ─────────
            if x == cxmin and ymin <= y <= arm_bottom_y:
                x_min = cxmin
                x_max = cxmin + width
                y_min = ymin
                y_max = arm_bottom_y
    
            elif x == cxmax and ymin <= y <= arm_bottom_y:
                x_max = cxmax
                x_min = cxmax - width
                y_min = ymin
                y_max = arm_bottom_y
    
            elif y == ymin:
                y_min = ymin
                y_max = ymin + width
                x_min = cxmin
                x_max = cxmax
    
            # ───────── Goal arm walls ─────────
            elif y == ymax:
                y_max = ymax
                y_min = ymax - width
                x_min = xmin
                x_max = xmax
    
            elif y == arm_bottom_y and x <= cxmin:
                y_min = arm_bottom_y
                y_max = arm_bottom_y + width
                x_min = xmin
                x_max = cxmin
                
            elif y == arm_bottom_y and x >= cxmax:
                y_min = arm_bottom_y
                y_max = arm_bottom_y + width
                x_min = cxmax
                x_max = xmax
    
            elif x == xmin and arm_bottom_y <= y <= ymax:
                x_min = xmin
                x_max = xmin + width
                y_min = arm_bottom_y
                y_max = ymax
    
            elif x == xmax and arm_bottom_y <= y <= ymax:
                x_max = xmax
                x_min = xmax - width
                y_min = arm_bottom_y
                y_max = ymax
    
            # ───────── Fallback (should not happen) ─────────
            else:
                x_min = y_min = 1e6
                x_max = y_max = 1e6
    
            self.borders_box.append([
                x_min - 0.01,
                x_max + 0.01,
                y_min - 0.01,
                y_max + 0.01
            ])
    
        print("Border_boxes (T-maze)", self.borders_box)  
        
    def assign_border_firing_field(self):
        width = self.net_dict["border"]["cells_prop"]["width"]
        border_locs = nest.GetPosition(self.pop_dict['border']['ids'])
        border_ids = self.pop_dict['border']['ids'].tolist()
        
        sim_env = self.env_dict["sim_env"]
        
        if sim_env == "tmaze":
            self.assign_border_firing_field_tmaze()
            return
        
        xmin = self.env_dict["environment"][sim_env]["xmin_position"]
        xmax = self.env_dict["environment"][sim_env]["xmax_position"]
        ymin = self.env_dict["environment"][sim_env]["ymin_position"]
        ymax = self.env_dict["environment"][sim_env]["ymax_position"]
                    
        # Initialize border box list
        self.borders_box = []
        
        # Loop through border cell IDs
        for i in range(len(border_ids)):
            x, y = border_locs[i]  # Get position of the current border cell
            
            # Initialize the bounds
            x_min, x_max, y_min, y_max = None, None, None, None
            
            # Determine x bounds
            if x == xmin:
                x_min = xmin
                x_max = x_min + width
            elif x == xmax:
                x_max = xmax
                x_min = x_max - width
            
            # Determine y bounds
            if y == ymin:
                y_min = ymin
                y_max = y_min + width
            elif y == ymax:
                y_max = ymax
                y_min = y_max - width
            
            # Default case for non-corner edges
            if x_min is None:
                x_min = xmin + width
                x_max = xmax - width
            if y_min is None:
                y_min = ymin + width
                y_max = ymax - width
            
            # Append the bounding box
            self.borders_box.append([x_min-0.01, x_max+0.01, y_min - 0.01, y_max + 0.01])
        print("Border_boxes",self.borders_box)
        
    def assign_obs_firing_field(self):
        
        obs_ids = self.pop_dict['obstacle']['ids']
        obs_locs = nest.GetPosition(obs_ids)
        obs_params = self.env_dict["environment"]["obstacles"]
        
        self.obs_box = []
        for center, vert, horiz in zip(obs_params["centers"], obs_params["vert_lengths"], obs_params["horiz_lengths"]):
            
            xmin = center[0]-horiz/2
            xmax = center[0]+horiz/2
            ymin = center[1]-vert/2
            ymax = center[1]+vert/2
            
            for i in range(len(obs_ids)):
                x, y = obs_locs[i]
                
                x_min, x_max, y_min, y_max = None, None, None, None
                
                ###############################################################
                # Define firing fields from border to center of obstacle. Not sure about this
                ###############################################################
                # Determine x bounds
                if x == xmin:
                    x_min = xmin
                    x_max = x_min + horiz/2
                elif x == xmax:
                    x_max = xmax
                    x_min = x_max - horiz/2
                
                # Determine y bounds
                if y == ymin:
                    y_min = ymin
                    y_max = y_min + vert/2
                elif y == ymax:
                    y_max = ymax
                    y_min = y_max - vert/2
                
                # Default case for non-corner edges
                if x_min is None:
                    x_min = xmin
                    x_max = xmax
                if y_min is None:
                    y_min = ymin 
                    y_max = ymax
                
                # Append the bounding box
                self.obs_box.append([x_min-0.01, x_max+0.01, y_min - 0.01, y_max + 0.01])
                    
        print(f"Obstacle boxes set at {self.obs_box}")
        
    def initialize_border(self):

        border_ids = self.pop_dict['border']['ids'].tolist()
        action_ids = self.pop_dict['action']['ids'].tolist()
        min_border_ids = np.min(border_ids)
        min_action_ids = np.min(action_ids)
        try:
            obs_ids = self.pop_dict['obstacle']['ids']
        except KeyError:
            obs_ids = []

        # This gets the ids in sets of three, which correspond 
        # to the three border cells on each boundary of the 
        # environment (corner + wall + corner)
        if self.sim_env == 'openfield':
            border_id_blocks = [[border_ids[i - 1], 
                                 border_ids[i], 
                                 border_ids[i+1]] for i in range(0, 8, 2)]
        
        # Getting the border cells for tmaze environments is
        # much messier, and must be done explicitly
        elif self.sim_env == 'tmaze':
            blocks_dummy = [
                    [border_ids[0:2] + border_ids[13:]],
                    [border_ids[1:4] + border_ids[5:7]],
                    [border_ids[3:5] + border_ids[6:9] + border_ids[10:12]],
                    [border_ids[8:10] + border_ids[11:]]
                    ]

            # For some reason, the blocks are added as tuples and need to be 
            # unpacked before their contents can be used
            border_id_blocks = []
            for block in blocks_dummy:
                border_id_blocks.append(list(*block))

        print('border_id_blocks',border_id_blocks)
        phase = 0
        for selected_border_ids in border_id_blocks:
            # Get actions cells for current phase, then increment phase
            # for the next set of desired action cells
            selected_border_ids = selected_border_ids - min_border_ids
            selected_action_ids = self.border_finder(phase)

            selected_action_ids =selected_action_ids - min_action_ids
            print('selected_action_ids',selected_action_ids,'for the selected_border_ids ',selected_border_ids)
            #print('node_collection1',self.pop_dict['border']['ids'][selected_border_ids])
            #print('node_collection',[self.pop_dict['border']['ids'][i] for i in selected_border_ids] )
            #conn_tmp = nest.GetConnections([self.pop_dict['border']['ids'][i] for i in selected_border_ids],[self.pop_dict['action']['ids'][i] for i in selected_action_ids])

            border_node_ids = np.array(self.pop_dict['border']['ids'])  # Convert to NumPy array for flexibility
            action_node_ids = np.array(self.pop_dict['action']['ids'])

            # Use selected indices to get subsets
            selected_border_nodes = border_node_ids[selected_border_ids]
            selected_action_nodes = action_node_ids[selected_action_ids]
            # Sort the subsets to comply with NEST's requirements
            selected_border_nodes = np.sort(selected_border_nodes)
            selected_action_nodes = np.sort(selected_action_nodes)

            # Convert back to NodeCollection
            border_nodes = nest.NodeCollection(selected_border_nodes)
            action_nodes = nest.NodeCollection(selected_action_nodes)

            # Retrieve connections between selected nodes
            conn_tmp = nest.GetConnections(border_nodes, action_nodes)



            nest.SetStatus(conn_tmp, {'weight': -200.0})
            phase += np.pi / 2
            phase %= 2*np.pi
        
        # phase = np.pi
        phase = 1/2*np.pi
        for obs_id in obs_ids:
            selected_action_ids = self.border_finder(phase)
            action_nodes = nest.NodeCollection(selected_action_ids)
            conn_tmp = nest.GetConnections(obs_id, action_nodes)
            nest.SetStatus(conn_tmp, {'weight': -500.0})
            # phase += np.pi / 2
            # phase %= 2*np.pi # reset at boundary
        
    # gets the action cells associated with the given phase (direction)
    def border_finder(self, phase, trg='action'):
        if phase == 0:
            sel_dir = (np.abs(self.pop_dict[trg]['prop_dic']['action_phase'] - phase) <= np.pi / 2 + np.pi/12) | (
                    np.abs(self.pop_dict[trg]['prop_dic']['action_phase'] - phase) >= 3 * np.pi / 2 - np.pi/12)
            sel_trg_id = np.array(self.pop_dict[trg]['ids'])[sel_dir]
        else:
            sel_dir = np.abs(self.pop_dict[trg]['prop_dic']['action_phase'] - phase) <= np.pi / 2 + np.pi/12
            sel_trg_id = np.array(self.pop_dict[trg]['ids'])[sel_dir]
        return sel_trg_id.tolist()