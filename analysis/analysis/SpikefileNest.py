#!/usr/bin/env python3

import os
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats


class SpikefileNest():
    """
    Opening .gdf file and managing the data.

    Parameters
    ----------
    data_path: String
        The location of the spike file.
    filename: String
        The name of the spike file.
    fig_path: any or None, default None
    -----------
    fig_path
    bin_width
    ms_scale
    neuron_ids
    spk_data
    max_time
    time_vec     [calc_avg_fr]
    fr_vec       [calc_avg_fr]
    fr_vec_smth  [smooth_avg_fr]
    """

    def __init__(self, data_path, filename, fig_path=None, spatial=False):

        print("Starting processing spiking data from {} ...\n".format(filename))
        self.data_path = data_path
        
        if spatial:
            neuronID_filepath = os.path.join(data_path, '{}ID_pos.dat'.format(filename.split('-')[0]))
            self.neuronID_df = pd.read_csv(neuronID_filepath,sep='\t',header=0)

        self.file_path = os.path.join(data_path, filename)
        if not os.path.exists(self.file_path):
            self._file_path_does_not_exist_error()

        self.fig_path = fig_path
        self.bin_width = 50.0
        self.ms_scale = 1000.0

        if fig_path is not None:
            self._create_fig_path_if_not_exists()

        self.read_spike_files(spatial=spatial)
        with open('../network/network_params_spikingnet.json', 'r') as fl:
            self.net_dict = json.load(fl)

    def _file_path_does_not_exist_error(self):
        print(
            'Could not find {}. Check whether the data file exists and whether the path to the file is correct!'.format(
                self.file_path))
        raise FileNotFoundError

    def _create_fig_path_if_not_exists(self):
        if not os.path.exists(self.fig_path):
            os.makedirs(self.fig_path)

    # TODO: Make privatespk
    def read_spike_files(self, spatial=False):
        print('\tspikefile_nest: Reading file: {}'.format(self.file_path))
        
        # Skip the first two lines and read data
        spk_data = pd.read_csv(self.file_path, sep='\t', comment='#', skiprows=2)

        # Convert to numeric and handle invalid data

        spk_data['sender'] = pd.to_numeric(spk_data['sender'], errors='coerce').astype('Int64')  # Convert to nullable integer
        spk_data['time_ms'] = pd.to_numeric(spk_data['time_ms'], errors='coerce')
        spk_data.dropna(inplace=True)

        # Convert 'sender' to standard int type for further operations
        spk_data['sender'] = spk_data['sender'].astype(int)
        spk_data.dropna(inplace=True)

        if spatial:
            grp = spk_data.groupby(by='sender')
            self.neuron_ids = self.neuronID_df['id']
            # Uncomment if needed:
            # print(np.sort(spk_data.sender.unique()), len(np.sort(spk_data.sender.unique())))
        else:
            spk_data.sender = spk_data.sender - spk_data.sender.min()
            grp = spk_data.groupby(by='sender')
            self.neuron_ids = np.sort(spk_data.sender.unique())
           # print(self.neuron_ids)
            
        self.spk_data = grp
        
       
        # Handle max_time calculation based on new column name
        if len(spk_data.time_ms.values) != 0:
            self.max_time = spk_data.time_ms.values.max()
        else:
            self.max_time = 0

        #print(self.max_time)


        
    def check_pop_size(self, filename):
        """
        Checks the given spike file against a data file containing the entire
        cell population. This is necessary for plotting populations where
        not every cell fires.

        Parameters
        ----------
        filename: string
            the filename of the file which contains the full list of cells in
            the population
            
        TODO: This hasn't been extensively tested and may lead to some 
        irregularities in spike plots
        """
        file_path = os.path.join(self.data_path, filename)
        
        if "action" in filename.lower():
            pop_data = pd.read_csv(
            file_path, 
            sep='\t', 
            names=['id', 'x', 'y'], 
            index_col=False, 
            skiprows=1 )
            
            # Convert 'id' to integer, handling possible NaNs gracefully
            pop_data['id'] = pd.to_numeric(pop_data['id'], errors='coerce').astype('Int64')
            # Save neuron IDs and normalize
            pop_data['id'] = pop_data['id'] - pop_data['id'].min()
            self.neuron_ids = np.array(pop_data['id'])
        else:
            pop_data = pd.read_csv(self.file_path, sep='\t', names=['sender', 'time_ms'], index_col=False, skiprows=2)
            pop_data['sender'] = pd.to_numeric(pop_data['sender'], errors='coerce').astype('Int64')
            self.neuron_ids = np.array(pop_data.sender)
            pop_data.sender = pop_data.sender - pop_data.sender.min()
            


    def calc_avg_fr(self, bin_size=1):
        """
        Calculating the average firing rate.

        Parameters
        ----------
        bin_size: int
        """

        print('\tspikefile_nest: Calculating average firing rate, bin={}ms ...\n'.format(bin_size))

        self.time_vec = np.arange(start=0., stop=self.max_time, step=bin_size)
        self.hist_edges = (self.time_vec[:-1] + self.time_vec[1:]) / 2

        self.fr_vec = np.zeros(shape=(self.neuron_ids.max() + self.neuron_ids.min() + 1, self.time_vec.size - 1))
        
        #print(self.neuron_ids)
        #print(self.spk_data[['sender']].head())

        for k_ in self.neuron_ids:
            try:
                tmp_spks = self.spk_data.get_group(k_).time_ms.values
               # print(f"Neuron ID {k_}: Spike Times:", tmp_spks)

                self.fr_vec[k_, :] = np.histogram(tmp_spks, bins=self.time_vec)[0]
            except KeyError:
                continue
        self.fr_vec = self.fr_vec * 1000 / bin_size
        #print("non_spataial_av_firing",self.fr_vec)
        self.smooth_avg_fr()

    def avg_fr_spatial(self, cell_type, bin_size=1):
        """
        Returns the average firing rate of spatially distributed cell_type neurons in 2D

        Parameters
        ----------
        cell_type: str
        """        
        print()
        if cell_type == "place":
            self.nrows = self.net_dict[cell_type]["cells_prop"]["p_nrows"]
            self.ncols = self.net_dict[cell_type]["cells_prop"]["p_ncols"]
        elif cell_type == "layer2":
            self.nrows = self.net_dict[cell_type]["cells_prop"]["l2_nrows"]
            self.ncols = self.net_dict[cell_type]["cells_prop"]["l2_ncols"]
        elif cell_type == "layer2_inh":
            self.nrows = self.net_dict[cell_type]["cells_prop"]["l2_inh_nrows"]
            self.ncols = self.net_dict[cell_type]["cells_prop"]["l2_inh_ncols"]
        else:
            print("2D representation not implemented for "+cell_type)
        #print(self.nrows,self.ncols)
        self.time_vec = np.arange(start=0., stop=self.max_time, step=bin_size)
        self.hist_edges = (self.time_vec[:-1] + self.time_vec[1:]) / 2
        fr_mat = np.zeros((self.time_vec.size - 1,self.nrows*self.ncols)) #self.fr_mat
        for i, k_ in enumerate(self.neuron_ids):
            try:
                tmp_spks = self.spk_data.get_group(k_).time_ms.values
                fr_mat[:, i] = np.histogram(tmp_spks, bins=self.time_vec)[0]
            except:
              #  print(f'no spike data of id {k_}')
                fr_mat[:,i] = 0
        self.fr_mat = fr_mat * 1000 / bin_size
        self.smooth_avg_fr(spatial=True)
        
        #self.fr_mat=np.reshape(self.fr_mat,(-1,self.nrows,self.ncols)) #fr aranged spatially for each time point
       

    # TODO: Make private
    def smooth_avg_fr(self, win_size=5,spatial=False):
        """
        Smooths the average firing rate.

        Parameters
        ----------
        win_size: int
        """
        # TODO: Doesn't this require calc_avg_fr?
        print('\tspikefile_nest: Smoothing average firing rate,' + ' window={}ms ...\n'.format(win_size))

        window = np.ones(win_size)
        window = window / window.size

        if spatial:
            self.fr_mat_smth = np.zeros_like(self.fr_mat)
            for k_ in range(self.fr_mat.shape[1]):
                self.fr_mat_smth[:, k_] = np.convolve(self.fr_mat[:, k_], window, mode='same')
            self.fr_mat_smth = np.reshape(self.fr_mat_smth,(-1,self.ncols,self.nrows))
        else:
            self.fr_vec_smth = np.zeros_like(self.fr_vec)
            for k_ in self.neuron_ids:
                self.fr_vec_smth[k_, :] = np.convolve(self.fr_vec[k_, :], window, mode='same')
            print("non_spatial_av_firing_smooth",self.fr_vec_smth)
    def calc_isi(self, stop_isi=100., bin_size=1.):
        """
        Calculate the ISI distribution.

        Parameters
        ----------
        bin_size: float
        """
        print('\tspikefile_nest: Calculating ISI distribution,', ' bin={}  & max(ISI)>={}'.format(bin_size, stop_isi))

        hist_edges = np.arange(start=0., stop=stop_isi, step=bin_size)
        self.hist_edges_isi = (hist_edges[:-1] + hist_edges[1:]) / 2
        self.hist_vals_isi = np.zeros(
            shape=((self.neuron_ids.max() + self.neuron_ids.min() + 1), self.hist_edges_isi.size))

        self.cv = np.zeros(shape=(self.neuron_ids.max() + self.neuron_ids.min() + 1))

        for k_ in self.neuron_ids:
            tmp_spks = self.spk_data.get_group(k_).time_ms.values
            print(k_, tmp_spks.sort())
            diff = np.diff(np.sort(tmp_spks))
            self.cv[k_] = stats.variation(diff)
            self.hist_vals_isi[k_, :] = np.histogram(diff, bins=hist_edges, density=True)[0]


    def plot_avg_fr(self, fig_filename, tr_times, frm='pdf'):
        """
        Calculate the average firing rate.
        Requires calc_avg_fr() to have run.
    
        Parameters
        ----------
        fig_filename: str
        tr_times: list containing dictionaries in format {trial, start_time, end_time}
        frm: str
        """
        print('\tspikefile_nest: Plotting average firing rate' + ' and saving it as {}.{}'.format(fig_filename, frm))

        if not hasattr(self, 'fr_vec'):
            self.calc_avg_fr()
        figfile_path = os.path.join(self.fig_path, fig_filename)
        os.makedirs(figfile_path, exist_ok=True)
        fig, ax = plt.subplots()
        neuron_ids = np.arange(self.neuron_ids.min(), self.neuron_ids.max() + 1)
        im = ax.pcolor(self.hist_edges, neuron_ids, self.fr_vec_smth, edgecolors='none')
        ax.set_ylabel('Neuron IDs')
        ax.set_xlabel('Time (ms)')
        plt.colorbar(im)
        for tr_time in tr_times:
            ax.set_xlim([tr_time["start_time"], tr_time["end_time"]])
            ax.set_xticks([tr_time["start_time"], tr_time["start_time"] + 0.5 *(tr_time["end_time"]-tr_time["start_time"]), tr_time["end_time"]])
            ax.set_title(f"{fig_filename} plot for trial {tr_time['trial']}")
            fig.savefig(figfile_path + f"/{fig_filename}_colorplot_tr_" + str(tr_time["trial"]) +'.{}'.format(frm), format=frm)
        ax.set_xlim([tr_times[0]["start_time"], tr_times[-1]["end_time"]])
        ax.set_xticks([tr_times[0]["start_time"], tr_times[0]["start_time"] + 0.5 *(tr_times[-1]["end_time"]-tr_times[0]["start_time"]), tr_times[-1]["end_time"]])
        ax.set_title(f"{fig_filename} plot for all trials")
        fig.savefig(figfile_path + f"/{fig_filename}_colorplot" +'.{}'.format(frm), format=frm)
        plt.close(fig)

    def plot_avg_fr_cmap(self, tr_times):
        
        # Get the trial time windows for rest and non-rest periods
        trials_data = pd.read_csv(os.path.join(self.data_path,'trials_params.dat'), sep="\t")
        trial_type = np.array(trials_data["trial_type"])
        max_tr_dur = np.array(trials_data["max_tr_dur"])
        index_explore = np.where(trial_type == "explore")[0]  # Non-rest periods
        explore_periods = []
        explore_total_period = 0.0
        
        if len(tr_times)<len(index_explore):
            index_explore=index_explore[:len(tr_times)]
        for i in index_explore:
            explore_periods.extend([tr_times[i]["start_time"], tr_times[i]["end_time"]])
            explore_total_period += max_tr_dur[i]

        # Get the location of the neurons
        l2_fields = pd.read_csv(os.path.join(self.data_path, 'layer2ID_pos.dat'), sep='\t')
        l2_locs = l2_fields.to_numpy()[:, 1:]
        all_layer_ids = l2_fields.id.values
        x_layer2 = l2_locs[:, 0]
        y_layer2 = l2_locs[:, 1]
        
        # Get the data for rate of neurons
        filename = "layer2-0.gdf"
        file_path = os.path.join(self.data_path, filename)
        data = pd.read_csv(file_path, sep='\t', header=2)
        
        # Compute average firing rate in each trial for each neuron in layer 2 and sort by ascending neuron ID for non-rest periods
        tr=1
        for i in range(0, len(explore_periods), 2):
            # Filter data within explore period
            trial_data = data[np.logical_or.reduce([(data["time_ms"] >= explore_periods[i]) & 
                                                    (data["time_ms"] <= explore_periods[i+1])])]
        
            tr_dur = explore_periods[i+1]-explore_periods[i]
        
            explore_firing_rates = trial_data.groupby("sender").size().reindex(all_layer_ids, fill_value=0) / (tr_dur / 1000)
            explore_firing_rates = explore_firing_rates.sort_index()
            
            # Plot heatmap for non-rest periods
            plt.figure(figsize=(8, 6))
            scatter = plt.scatter(x_layer2, y_layer2, c=explore_firing_rates, cmap='viridis', edgecolors='k', s=50)
            plt.colorbar(scatter, label="Average Firing Rate (Hz)")
            plt.xlabel("X Position")
            plt.ylabel("Y Position")
            plt.title(f"Average Neuron Firing Rate in Layer 2 Trial {tr}")
    
            save_path = os.path.join(self.fig_path, f"Heat_Map_Rate_explore_tr{tr}.png")
            plt.savefig(save_path, format='png')
            plt.legend()
            tr+=1
        
    def plot_isi(self, fig_filename, frm='pdf'):
        """
        Plot the ISI distribution.
    
        Parameters
        ----------
        fig_filename: str
        frm: str
        """
        print('\tspikefile_nest: Plotting ISI distribution' + ' and saving it as {}.{}'.format(fig_filename, frm))

        figfile_path = os.path.join(self.fig_path, fig_filename)

        fig, ax = plt.subplots()
        ax.plot(self.hist_edges_isi, self.hist_vals_isi.T)
        ax.set_ylabel('Probability')
        ax.set_xlabel('Interspike interval (ms)')
        fig.savefig(figfile_path + '.{}'.format(frm), format=frm)

        fig, ax = plt.subplots()
        neuron_ids = np.arange(self.neuron_ids.min(), self.neuron_ids.max() + 1)
        ax.pcolormesh(self.hist_edges_isi, neuron_ids, self.hist_vals_isi)
        ax.set_ylabel('Probability')
        ax.set_xlabel('Interspike interval (ms)')
        fig.savefig(figfile_path + '_colorplot.{}'.format(frm), format=frm)
