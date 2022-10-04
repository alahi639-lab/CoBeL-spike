#!/usr/bin/env python3

import json
import os
import shutil
import numpy as np
import re
import pert12
import sys

class Pert:
    """
    A class to enable running the project multiple times with defined variations.
    
    Attributes
    ----------
    target_dir : str
        where the output data is stored.

        inside of `target_dir` the naming convention of a pertubation is X-abc:Y
        with X being the first letter of the first nested key, abc being the
        name of the last nested key and Y being the value.
    """
    def __init__(self, network_params_spikingnet, openfield, sim_params, nest_openfield_music, pert_list, start_seed, end_seed):
        self.network_params_spikingnet = network_params_spikingnet
        self.openfield = openfield
        self.sim_params = sim_params
        self.nest_openfield_music = nest_openfield_music
        self.pert_list = pert_list
        self.pert_keys = []
        self.pert_values = []
        self.target_dir = os.path.abspath('../data/test')
        self.start_seed = start_seed
        self.end_seed = end_seed
        self.jobqueue = []
        self.port_nums = np.arange(1, 9) # TODO: list of increments
        self.current_port_id = 0

        self.iterate_pert_list()
        self.current_pert_id = 0
        if len(self.pert_values) > 0:
            self._set_pertubations()
            self._run_through_pertubations()
        else:
            self._run('no-pert')

    def iterate_pert_list(self):
        self._iterate_pert_list(self.pert_list, [])

    def _iterate_pert_list(self, pert_dict, previous_keys):
        for key in pert_dict:
            keys = previous_keys + [key]
            if isinstance(pert_dict.get(key), dict):
                self._iterate_pert_list(pert_dict[key], keys)
            else:
                self._handle_pert_instance(keys, pert_dict.get(key))
        
    """ Used for iterate_pert_list """
    def _get_base_dict_and_key(self, keys):
        base = self._get_base(keys[0])
        base_dict = base
        for key in keys[1:-1]:
            base_dict = base_dict.get(key)
        key = keys[-1]
        return base_dict, key

    """ Used for iterate_pert_list """
    def _handle_pert_instance(self, keys, pert_value):
        base_dict, key = self._get_base_dict_and_key(keys)
        # base_dict[key] now represents pert_value
        if isinstance(base_dict.get(key), type(list)):
            if isinstance(pert_value, (list, np.ndarray)):
                base_list = np.array(base_dict.get(key))
                pert_list = np.array(pert_value)
                if base_list.shape == pert_list.shape and base_list.dtype == pert_list.dtype:
                    base_dict[key] = pert_value
                else: # value represents pertubation
                    self.pert_keys.append(keys)
                    self.pert_values.append(pert_value)
                return
                    
        if isinstance(base_dict.get(key), type(pert_value)):
            base_dict[key] = pert_value
            # same types, just override
            
            
        elif isinstance(pert_value, list):
            self.pert_keys.append(keys)
            self.pert_values.append(pert_value)
        else:
            print('MISTAKE!')
            # different types, can't handle them TODO error
            pass

    def _get_base(self, key):
        _dict = {
            'nest_openfield_music': self.nest_openfield_music,
            'network_params_spikingnet': self.network_params_spikingnet,
            'openfield': self.openfield,
            'sim_params': self.sim_params
        }
        return _dict[key]

    def _set_pertubations(self):
        # assumption: pert_keys and pert_values have the same size
        print("test")
        self.combinations = np.array(np.meshgrid(*self.pert_values)).T.reshape(-1, len(self.pert_values))

    def _run_through_pertubations(self):
        tmp_port = 1555
        for combination in self.combinations:
            pert_id_blocks = []
            for idx, keys in enumerate(self.pert_keys):
                value, id_block = self._set_value(keys, combination[idx])
                pert_id_blocks.append(id_block)
            pert_id = '_'.join(pert_id_blocks)
            self.jobqueue.append(pert_id)

            # build folders
            baseport = 1550 # change
            port = tmp_port
            tmp_port += 10
            dir = os.path.join(self.target_dir, pert_id + "_scr")
            self.build_scr_folder(dir, pert_id)
            # set port
            openfield_path = os.path.join(dir, "openfield/openfield.json")
            with open(openfield_path, 'r+') as file:
                data = json.load(file)
                print(data)
                data['RewardSender']['socket'] = port
                data['ObservationSender']['socket'] = port+1
                data['CommandReceiver']['socket'] = port+2
                
                file.seek(0)
                json.dump(data, file)
                from update_classes import File_operation as f
                musicfile = os.path.join(dir, "openfield/nest_openfield.music")
                op = f(openfield_path, musicfile)

                op.update_port(port)
                op.update_musicfile(musicfile)

            # self._run(pert_id)
        self.run_parallel()

    def _set_value(self, keys, value):
        base_dict, key = self._get_base_dict_and_key(keys)
        base_dict[key] = value
        id_block = '%s-%s:%s' % (keys[1][0].capitalize(), key, str(base_dict[key]))
        return (value, id_block)
    
    def _get_current_port(self):
        port = self.port_nums(self.current_port_id)
        self.current_port_id += 1
        if self.current_port_id >= len(self.port_nums):
            self.current_pert_id = 0
        return port

    """
    Runs a pertubation instance. Deprecated?
    """
    def _run(self, pert_id):
        scr_dir = os.path.join(self.target_dir, pert_id + "_scr")
        self.build_scr_folder(scr_dir, pert_id)
        self.run_sim(scr_dir, pert_id)
    
    def build_scr_folder(self, scr_dir, pert_id):
        """
        assign new perturbation vaue(s)

        define and create directories for scripts and results
        the scripts would be deleted after the simulation
        """
        
        
        if os.path.exists(scr_dir):
            try:
                shutil.rmtree(scr_dir)
            except OSError as e:
                print('Error: %s - %s' % (e.filename, e.strerror))
                # TODO: Handle Error
        
        rslt_dir = os.path.join(self.target_dir, pert_id+"_rslt")
        openfield_dir = os.path.join(scr_dir, 'openfield')
        
        print("Creating the directory '{}' ".format(openfield_dir) + 
        "for this set of simulations ...")
        # TODO: Does directory exist
        os.makedirs(openfield_dir, exist_ok=True)
        print("Creating the directory '{}' ".format(rslt_dir) + 
        "for this set of simulations ...")
        os.makedirs(rslt_dir, exist_ok=True)

        # change the "data_path" in 'sim_params.json' which will be
        # saved in the new folder
        
        # TODO: Absolute path
        self.sim_params['data_path'] = os.path.join( '../../', pert_id+"_rslt/data-tr1")
        # copying the files  to a new folder in order to make paralel simulations 
        # possible.
        par_files = ['network_params_spikingnet.json' , 
                    'openfield.json', 'sim_params.json']
        
        par_alias = [self.network_params_spikingnet, self.openfield, self.sim_params]
        
        print("Storing updated files to the simulation directory ...")

        for i in range(len(par_alias)):
            with open(os.path.join(scr_dir+'/openfield',
                                par_files[i]),'w') as fl:
                json.dump(par_alias[i], fl)
        with open(os.path.join(scr_dir+'/openfield','nest_openfield.music'), 'w') as f:
            for item in self.nest_openfield_music:
                f.write("%s" % item)

        print("Copying other parameter files ...")

        other_files = ['create_dirs.py', 'create_grid_positions.py', 'hostfile',
                'copy_par_files.py','update_classes.py','update_music_file.py',
                'update_random_seed.py', 'run_sim_openfield.sh',
                'run_sim_openfield_recursive.sh', 'hostfile']

        print("Copying shell, python and music scripts ...")

        for f in other_files:
            print('Copying {} to {} ...'.format(f, scr_dir+"/openfield"))
            shutil.copy2(os.path.join('./', f),
                        os.path.join(scr_dir+"/openfield", f))
        
        print("Copying other folders ...")

        if not os.path.exists(scr_dir+'/analysis'):
        #copy anlysis folder
            shutil.copytree("../analysis", scr_dir+'/analysis')

        if not os.path.exists(scr_dir+'/actor_critic_network'):
            #copy actor_critic_network folder
            shutil.copytree("../actor_critic_network", scr_dir+'/actor_critic_network')
        
        if not os.path.exists(scr_dir+'/gym_env'):
            #copy gym_env folder
            shutil.copytree("../gym_env", scr_dir+'/gym_env')
        
        if not os.path.exists(scr_dir+'/hpc'):
            #copy hpc folder
            shutil.copytree("../hpc", scr_dir+'/hpc')

        if not os.path.exists(scr_dir+'/misc'):
            #copy misc folder
            shutil.copytree("../misc", scr_dir+'/misc')

    def run_parallel(self):
        try:
            num_of_cores = os.cpu_count()
        except NotImplementedError as e:
            print("Could not read the CPUs in the system. Uses only one.", sys.stderr)
            num_of_cores = 1
        core_limit = pert12.limit_num_of_cores
        if core_limit is not None and core_limit < num_of_cores:
            num_of_cores = core_limit
        cores_per_sim = pert12.num_cores_per_sim
        size = num_of_cores // cores_per_sim
        print("size is " + str(size))
        rsn_start = self.start_seed
        rsn_end = self.end_seed
        rsn = str(rsn_start) + " " + str(rsn_end) + " "

        while len(self.jobqueue) > 0:
            if size > len(self.jobqueue):
                size = len(self.jobqueue)

            ids = self.jobqueue[:size]

            locations = list(map(lambda id: os.path.join(self.target_dir, id + "_scr"), ids))
            os.system('./parallell.sh ' + rsn + ' '.join(locations))
            self.jobqueue = self.jobqueue[size:]


    def run_sim(self, scr_dir, pert_id):
        """
        Runs the simulation

        Parameters
        ----------
        src_dir : str
            the path to the directory where the source of the current pertubation is
        pert_id : str
            the name of the current pertubation
        """
        os.chdir(os.path.join(scr_dir, "openfield"))
        rsn_start = self.start_seed
        rsn_end = self.end_seed
        rsn = str(rsn_start) + " " + str(rsn_end)
        os.system('time ./run_sim_openfield_recursive.sh '+rsn)
        os.system('cp tracklength_log_file.txt '+ os.path.join( '../../', pert_id+"_rslt/"))
        os.chdir("../..")
        for i in np.arange(rsn_start,rsn_end)+1:
            dummy1 = 'data-tr%i' % i
            dummy2 = 'data-tr%i_test' % i
            resultpath = os.path.join('.', '%s_rslt' % pert_id)
            try:
                shutil.rmtree(os.path.join(resultpath, dummy1))
                shutil.rmtree(os.path.join(resultpath, dummy2))
            except OSError as e:
                print('%s - %s' % (e.filename, e.strerror))
        os.chdir("../../openfield/")
        return


    def nest_openfield_music_update(nest_openfield_music_line, adr_pert_val):
        """
        Return an updated port line by adding adr_pert_val to it
        """
        crnt_val = int(re.findall(r"\d+", nest_openfield_music_line)[0])
        return nest_openfield_music_line.replace(str(crnt_val), str(int(crnt_val)+adr_pert_val))


    # nest_openfield_music[29] = nest_openfield_music[29].replace('place',flag_list["network_params_spikingnet['place']['representation_type']"][1:-1])

    # this function calls all of the keys in pert_list to check
    # if they are already existed in parameter files.
    def test_pert_list(pert_list):
        for key in pert_list:
            exec('test='+key)
        return

def main():
    with open('network_params_spikingnet.json', 'r') as fl:
        network_params_spikingnet = json.load(fl)
        
    with open('openfield.json', 'r') as fl:
        openfield = json.load(fl)

    with open('sim_params.json', 'r') as fl:
        sim_params = json.load(fl)

    with open('nest_openfield.music', 'r') as fl:
        nest_openfield_music = fl.readlines()
    
    pert_list = pert12.pert_list
    start_seed = pert12.start_seed
    end_seed = pert12.end_seed
    pert = Pert(network_params_spikingnet, openfield, sim_params, nest_openfield_music, pert_list, start_seed, end_seed)

if __name__ == '__main__':
    main()