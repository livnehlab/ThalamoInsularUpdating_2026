"""Build the day-1 manifold of each mouse of the water and food experiment.

First step of the water_food manifold analysis. For every mouse, the activity of
all cells on day 1 is binned, normalised, reduced with two rounds of Laplacian
eigenmaps and clustered. The result is saved under MANIFOLD_PATH/day1, where the
later water_food scripts read it. The clusters are then split by trial
(single_day_trial_split), and the manifold is plotted coloured by cluster.
"""
import shutil
import numpy as np
from os import remove
from os.path import join

from core.config import *
from core.mouse import Mouse
from core.experiment_constants import ExperimentConstants
from analysis.manifold import internal
from analysis.manifold.manifold_analyzer import (
    WATER_FOOD_MICE, PROCESSING_PATH, LEM_1, LEM_2, MAX_CLUSTERS, bin_matrix_manually, normalize_cells)
from analysis.manifold.manifold_visualizer import visualize_dataset, COLOR_MAP, get_cluster_labels
from analysis.manifold.water_food.single_day_trial_split import SingleDayTrialSplit

MICE = WATER_FOOD_MICE
DAYS = 'needs_days'
WEEK = 'needs_week'

DATA_PATH = join(MANIFOLD_PATH, 'day1')

BIN_SEC = 0.5


class Clustering(ExperimentConstants):
    """Day-1 manifold of one mouse: build, reduce, cluster and plot."""

    def __init__(self, mouse):
        super().__init__()
        self.mouse = mouse
        self.days = self.mouse.days
        self.sec_hz = mouse.days[0].sec_hz
        self.bin_value = int(self.sec_hz * BIN_SEC)

    def create_dataset(self, day_cells, data_name):
        """Bin and normalise every cell over the whole day, and save it as a dataset."""
        concatenated_cells = [np.concatenate(cell) for cell in day_cells]
        binned_activity = bin_matrix_manually(np.array(concatenated_cells), self.bin_value)
        normalized_cells = normalize_cells(binned_activity)
        internal.create_dataset(np.array(normalized_cells), data_name)

    def process_data(self, data_name):
        """Reduce the dataset with two rounds of Laplacian eigenmaps."""
        dataset_processing = [{'opcode': internal.REDUCE, 'params': LEM_1, 'alias': 'lem_1'},
                              {'opcode': internal.REDUCE, 'params': LEM_2, 'alias': 'lem_final'}]
        internal.process_dataset(dataset_name=data_name, op_list=dataset_processing)

    def build_cluster_map(self, data_name):
        """Cluster the reduced dataset and save the cluster map next to it."""
        internal.process_cluster_map(dataset_name=data_name, alias='lem_final', max_cluster_number=MAX_CLUSTERS)

    def run(self):
        """Build the day-1 manifold, split its clusters by trial and plot it."""
        internal._set_base_directory(PROCESSING_PATH)

        data_name = f'{self.mouse.name}_day1'
        day1 = self.days[0]

        # Processed on the local disk, the network drive is slow
        path_day_data = join(PROCESSING_PATH, 'day_data.npy')
        shutil.copy(day1.combined_data_dict_path(), path_day_data)
        day1_data = np.load(path_day_data, allow_pickle=True)[()]

        self.create_dataset(day1_data['cells'], data_name)
        self.process_data(data_name)
        self.build_cluster_map(data_name)

        shutil.move(join(PROCESSING_PATH, data_name), join(DATA_PATH, data_name))
        remove(path_day_data)

        trial_lengths = [len(t) for t in day1_data['water_licks']]
        SingleDayTrialSplit(self.mouse, self.bin_value).run(trial_lengths)

        cluster_labels = get_cluster_labels(data_name, DATA_PATH)
        reduced_dataset = np.load(join(DATA_PATH, data_name, 'lem_final.npy'))
        visualize_dataset(reduced_dataset,
                          join(RESULTS_PATH, 'water_food', 'manifold', 'day1_manifold', f'{self.mouse.name}.jpg'),
                          variable=cluster_labels,
                          color_map=COLOR_MAP)


def main():
    """Build the day-1 manifold of every mouse of the water and food experiment."""
    for mouse_dict in MICE:
        if DAYS in mouse_dict:
            mouse = Mouse(mouse_dict, mouse_dict[DAYS], mouse_dict[WEEK])
            process = Clustering(mouse)
            process.run()
            print(f'finished mouse {mouse.name}')


if __name__ == '__main__':
    main()
