"""Build two-day manifolds for each mouse of the water and food experiment.

For every mouse, the activity of all cells on two days is binned, normalised,
z-scored per day, concatenated, reduced with two rounds of Laplacian eigenmaps
and clustered. Three pairs are built: day 1 with the water day, day 3 with the
food day, and the water day with the food day. The results are saved under
MANIFOLD_PATH/water_food. The clusters are then split by trial
(two_days_trial_split) and plotted as heatmaps (two_days_trial_types).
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
from analysis.manifold.water_food.two_days_trial_split import TwoDaysTrialSplit
from analysis.manifold.water_food.two_days_trial_types import TwoDaysTrialTypes

MICE = WATER_FOOD_MICE
DAYS = 'needs_days'
WEEK = 'needs_week'

DATA_PATH = join(MANIFOLD_PATH, 'water_food')

BIN_SEC = 1


class Clustering(ExperimentConstants):
    """Two-day manifolds of one mouse: build, reduce, cluster and plot."""

    def __init__(self, mouse):
        super().__init__()
        self.mouse = mouse
        self.days = self.mouse.days
        self.sec_hz = mouse.days[0].sec_hz
        self.bin_value = self.sec_hz * BIN_SEC

    def create_dataset(self, day1_data, day2_data, data_name, final_len):
        """Bin, normalise and z-score every cell per day, and save both days as one dataset."""
        days_cells = [d['cells'] for d in [day1_data, day2_data]]
        separate_days_cells = []

        for d in days_cells:
            day_cells = [np.concatenate(cell[:final_len]) for cell in d]
            binned_activity = bin_matrix_manually(np.array(day_cells), self.bin_value)
            normalized_cells = normalize_cells(binned_activity)
            zscored_cells = [(cell - np.mean(cell)) / np.std(cell) for cell in normalized_cells]
            separate_days_cells.append(zscored_cells)

        cells = np.array([np.concatenate([separate_days_cells[day][cell] for day in range(len(separate_days_cells))])
                          for cell in range(len(separate_days_cells[0]))])
        internal.create_dataset(cells, data_name)

    def process_data(self, data_name):
        """Reduce the dataset with two rounds of Laplacian eigenmaps."""
        dataset_processing = [{'opcode': internal.REDUCE, 'params': LEM_1, 'alias': 'lem_1'},
                              {'opcode': internal.REDUCE, 'params': LEM_2, 'alias': 'lem_final'}]
        internal.process_dataset(dataset_name=data_name, op_list=dataset_processing)

    def build_cluster_map(self, data_name):
        """Cluster the reduced dataset and save the cluster map next to it."""
        internal.process_cluster_map(dataset_name=data_name, alias='lem_final', max_cluster_number=MAX_CLUSTERS)

    def visualize_by_days(self, day1_data, day2_data, data_name, fig_location, final_len):
        """Plot the two-day manifold, coloured by the day each time bin comes from."""
        labeling = []
        type_c = 0
        for d in [day1_data, day2_data]:
            type_c += 1
            trials_length = [len(t) for t in d['water_licks'][:final_len]]
            labeling.extend([type_c] * int(sum(trials_length) / self.bin_value))

        reduced_dataset = np.load(join(DATA_PATH, data_name, 'lem_final.npy'))
        color_map = {1: '#5dd8e3', 2: '#ed1d15'}

        if len(labeling) != reduced_dataset.shape[1]:
            raise ValueError(
                f'{data_name}: {len(labeling)} day labels for {reduced_dataset.shape[1]} time bins')

        visualize_dataset(reduced_dataset,
                          fig_location,
                          variable=labeling,
                          color_map=color_map,
                          alpha=0.05)

    def compare_between_days(self, day1, day2, name):
        """Build, cluster and plot the manifold of two days.

        Returns, for each of the two days, the frame count of each trial kept
        in the manifold.
        """
        internal._set_base_directory(PROCESSING_PATH)

        data_name = f'{self.mouse.name}_{name}'

        # Processed on the local disk, the network drive is slow
        path_day1_data = join(PROCESSING_PATH, 'day_1_data.npy')
        path_day2_data = join(PROCESSING_PATH, 'day_2_data.npy')
        shutil.copy(day1.combined_data_dict_path(), path_day1_data)
        shutil.copy(day2.combined_data_dict_path(), path_day2_data)

        day1_data = np.load(path_day1_data, allow_pickle=True)[()]
        day2_data = np.load(path_day2_data, allow_pickle=True)[()]
        final_len = min(int(len(day1_data['cues'])), int(len(day2_data['cues'])))

        self.create_dataset(day1_data, day2_data, data_name, final_len)
        self.process_data(data_name)
        self.build_cluster_map(data_name)

        shutil.move(join(PROCESSING_PATH, data_name), join(DATA_PATH, data_name))
        remove(path_day1_data)
        remove(path_day2_data)

        cluster_labels = get_cluster_labels(data_name, DATA_PATH)
        reduced_dataset = np.load(join(DATA_PATH, data_name, 'lem_final.npy'))
        visualize_dataset(reduced_dataset,
                          join(RESULTS_PATH, 'water_food', 'manifold', 'manifolds_structure', f'{data_name}.jpg'),
                          variable=cluster_labels,
                          color_map=COLOR_MAP)
        self.visualize_by_days(
            day1_data, day2_data, data_name,
            join(RESULTS_PATH, 'water_food', 'manifold', 'manifolds_by_days', f'{data_name}.jpg'), final_len)

        return [[len(t) for t in d['water_licks'][:final_len]] for d in [day1_data, day2_data]]

    def run(self):
        """Build the three two-day manifolds, split their clusters by trial and plot them."""
        day1 = self.days[0]
        water_day = self.days[1]
        day3 = self.days[2]
        food_day = self.days[3]

        water_lengths = self.compare_between_days(day1, water_day, 'water_water')
        food_lengths = self.compare_between_days(day3, food_day, 'food_food')
        both_lengths = self.compare_between_days(water_day, food_day, 'water_food')

        TwoDaysTrialSplit(self.mouse, self.bin_value).run(water_lengths, food_lengths, both_lengths)
        TwoDaysTrialTypes(self.mouse, bin_value=self.bin_value).run()


def main():
    """Build the two-day manifolds of every mouse of the water and food experiment."""
    for mouse_dict in MICE:
        if DAYS in mouse_dict:
            mouse = Mouse(mouse_dict, mouse_dict[DAYS], mouse_dict[WEEK])
            process = Clustering(mouse)
            process.run()
            print(f'finished mouse {mouse.name}')


if __name__ == '__main__':
    main()
