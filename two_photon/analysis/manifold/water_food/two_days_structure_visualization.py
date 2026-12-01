"""Plot one plane of the water-food manifold, coloured by day.

Reads the manifold built by two_days_manifold_creation from the water day and
the food day, and plots the plane of dimensions DIM_1 and DIM_2 alone, each time
bin coloured by the day it comes from. The number of time bins of each day is
taken from the clusters split into trials by two_days_trial_split.
"""
import numpy as np
from os.path import join

from core.config import *
from core.mouse import Mouse
from core.experiment_constants import ExperimentConstants
from analysis.manifold.manifold_analyzer import WATER_FOOD_MICE
from analysis.manifold.manifold_visualizer import visualize_specific_dimension

MICE = WATER_FOOD_MICE
DAYS = 'needs_days'
WEEK = 'needs_week'

DATA_PATH = join(MANIFOLD_PATH, 'water_food')
SAVE_PATH = join(RESULTS_PATH, 'water_food', 'manifold', 'two_days_specific_structure')
DIM_1 = 3
DIM_2 = 5


class TwoDaysPlane(ExperimentConstants):
    """One plane of the water-food manifold of one mouse."""

    def __init__(self, mouse, dim1, dim2):
        super().__init__()
        self.mouse = mouse
        self.dim1 = dim1
        self.dim2 = dim2
        self.week_data = mouse.week.data_dir_path

    def run(self):
        """Plot the plane, each time bin coloured by its day."""
        data_name = f'{self.mouse.name}_water_food'
        clusters_dict = np.load(join(self.week_data, 'manifold', 'binned_clusters_by_trials.npy'), allow_pickle=True)[()]

        labeling = []
        for type_c, day_key in enumerate(['both1', 'both2'], start=1):
            labeling.extend([type_c] * sum(len(trial) for trial in clusters_dict[day_key]))

        reduced_dataset = np.load(join(DATA_PATH, data_name, 'lem_final.npy'))
        color_map = {1: '#5dd8e3', 2: '#ed1d15'}

        visualize_specific_dimension(
            reduced_dataset,
            join(SAVE_PATH, f'{self.mouse.name}_{self.dim1}_{self.dim2}.svg'),
            self.dim1,
            self.dim2,
            variable=labeling,
            color_map=color_map,
            alpha=0.1)


def main():
    """Plot the chosen plane of the water-food manifold of every mouse."""
    for mouse_dict in MICE:
        if DAYS in mouse_dict:
            mouse = Mouse(mouse_dict, mouse_dict[DAYS], mouse_dict[WEEK])
            TwoDaysPlane(mouse, DIM_1, DIM_2).run()
            print(f'finished mouse {mouse.name}')


if __name__ == '__main__':
    main()
