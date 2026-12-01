"""Build the manifolds of the control and opto days of the optogenetics experiment.

For every mouse of the water and food consumption experiments with optogenetic
inhibition, the activity of all cells on the control day and on the opto day is
binned, z-scored, reduced and clustered, one manifold per day. Trials that only
trigger the light are left out. The reduction is two rounds of Laplacian
eigenmaps, saved under MANIFOLD_PATH/opto, or with ISOMAP set, PCA followed by
Isomap, saved under MANIFOLD_PATH/opto_isomap. The clusters are then split by
trial (opto_trial_split) and plotted as heatmaps (opto_trial_types).
"""
import shutil
import numpy as np
from os import remove
from os.path import join

from core.config import *
from core.mouse import Mouse
from core.experiment_constants import ExperimentConstants
from analysis.manifold import internal
from analysis.manifold.manifold_analyzer import PROCESSING_PATH, LEM_1, LEM_2, MAX_CLUSTERS, MAX_TRIALS
from analysis.manifold.manifold_visualizer import visualize_dataset, COLOR_MAP, get_cluster_labels
from analysis.manifold.opto_thalamus.opto_trial_split import OptoTrialSplit
from analysis.manifold.opto_thalamus.opto_trial_types import OptoTrialTypes

MICE = OPTO_MICE
REWARDS = ['water', 'food']

ISOMAP = False
if ISOMAP:
    DATA_PATH = join(MANIFOLD_PATH, 'opto_isomap')
    FIGURE_PATH = join(RESULTS_PATH, 'opto_thalamus', 'manifold_isomap')
    FINAL_ALIAS = 'isomap_final'
    NAME_SUFFIX = '_isomap'
else:
    DATA_PATH = join(MANIFOLD_PATH, 'opto')
    FIGURE_PATH = join(RESULTS_PATH, 'opto_thalamus', 'manifold')
    FINAL_ALIAS = 'lem_final'
    NAME_SUFFIX = ''

BIN_SEC = 0.5
PCA_MAX_DIMS = 100
ISOMAP_DIMS = 6
ISOMAP_NEIGHBORS = 70


class Clustering(ExperimentConstants):
    """Control-day and opto-day manifolds of one mouse: build, reduce, cluster and plot."""

    def __init__(self, mouse, reward):
        super().__init__()
        self.mouse = mouse
        self.days = [d for d in self.mouse.days if d.name[-1] != 'b']
        self.reward = reward
        self.sec_hz = mouse.days[0].sec_hz
        self.bin_value = int(self.sec_hz * BIN_SEC)

    def create_dataset(self, day_data, data_name, day):
        """Concatenate the first MAX_TRIALS trials of every cell, without the light-trigger trials.

        Returns the frame count of each trial kept.
        """
        relevant_index = [i for i, v in enumerate(day_data['trials_classification']) if v != day.opto_trigger][
                         :MAX_TRIALS]
        day_cells = np.array([np.concatenate([cell[i] for i in relevant_index]) for cell in day_data['cells']])
        internal.create_dataset(day_cells, data_name)
        return [len(day_data['water_licks'][i]) for i in relevant_index]

    def process_data(self, data_name):
        """Bin and z-score the dataset, then reduce it.

        Two rounds of Laplacian eigenmaps, or with ISOMAP set, PCA to at most
        half the number of cells followed by Isomap.
        """
        bin_params = {'bin_size': self.bin_value}
        scale_params = {'scale': 'Zscore'}
        dataset_processing = [{'opcode': internal.BIN, 'params': bin_params},
                              {'opcode': internal.SCALE, 'params': scale_params, 'alias': 'high_dim_clean'}]

        if ISOMAP:
            n_cells = internal.get_dataset(data_name).shape[0]
            pca_params = {'method': 'pca', 'ndim': min(PCA_MAX_DIMS, n_cells // 2)}
            isomap_params = {'method': 'isomap', 'ndim': ISOMAP_DIMS, 'n_neighbors': ISOMAP_NEIGHBORS}
            dataset_processing += [{'opcode': internal.REDUCE, 'params': pca_params, 'alias': 'pca'},
                                   {'opcode': internal.REDUCE, 'params': isomap_params, 'alias': 'isomap_final'}]
        else:
            dataset_processing += [{'opcode': internal.REDUCE, 'params': LEM_1, 'alias': 'lem_1'},
                                   {'opcode': internal.REDUCE, 'params': LEM_2, 'alias': 'lem_final'}]

        internal.process_dataset(data_name, op_list=dataset_processing)

    def build_cluster_map(self, data_name):
        """Cluster the reduced dataset and save the cluster map next to it."""
        internal.process_cluster_map(dataset_name=data_name, alias=FINAL_ALIAS, max_cluster_number=MAX_CLUSTERS)

    def process_day(self, day, name):
        """Build, cluster and plot the manifold of one day.

        Returns the frame count of each trial kept in the manifold.
        """
        internal._set_base_directory(PROCESSING_PATH)

        data_name = f'{self.mouse.name}_{name}'

        # Processed on the local disk, the network drive is slow
        path_day_data = join(PROCESSING_PATH, 'day_data.npy')
        shutil.copy(day.combined_data_dict_path(), path_day_data)
        day_data = np.load(path_day_data, allow_pickle=True)[()]

        trial_lengths = self.create_dataset(day_data, data_name, day)
        self.process_data(data_name)
        self.build_cluster_map(data_name)

        shutil.move(join(PROCESSING_PATH, data_name), join(DATA_PATH, data_name))
        remove(path_day_data)

        cluster_labels = get_cluster_labels(data_name, DATA_PATH)
        reduced_dataset = np.load(join(DATA_PATH, data_name, f'{FINAL_ALIAS}.npy'))
        visualize_dataset(reduced_dataset,
                          join(FIGURE_PATH, 'manifolds_structure', f'{data_name}.jpg'),
                          variable=cluster_labels,
                          color_map=COLOR_MAP)

        return trial_lengths

    def run(self):
        """Build both manifolds, split their clusters by trial and plot them."""
        control = self.days[1]
        opto = self.days[2]

        control_lengths = self.process_day(control, f'control_{self.reward}{NAME_SUFFIX}')
        opto_lengths = self.process_day(opto, f'opto_{self.reward}{NAME_SUFFIX}')

        OptoTrialSplit(self.mouse, self.reward, self.bin_value, isomap=ISOMAP).run(control_lengths, opto_lengths)
        OptoTrialTypes(self.mouse, self.reward, isomap=ISOMAP, figure_path=FIGURE_PATH, bin_value=self.bin_value).run()


def main():
    """Build the control-day and opto-day manifolds of every mouse, for water and food."""
    for reward in REWARDS:
        week = f'opto_{reward}_week'
        days = f'opto_{reward}_days'
        for mouse_dict in OPTO_MICE:
            if days in mouse_dict:
                mouse = Mouse(mouse_dict, mouse_dict[days], mouse_dict[week])
                process = Clustering(mouse, reward)
                process.run()
                print(f'finished mouse {mouse.name} {reward}')


if __name__ == '__main__':
    main()
