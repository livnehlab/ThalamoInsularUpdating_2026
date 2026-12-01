"""Plot the control-day and opto-day manifolds coloured by baseline and light period.

For every mouse of the water and food consumption experiments with optogenetic
inhibition, plots the manifold of the control day and of the opto day built by
opto_days_processing, keeping only the trials up to the last light trigger. Each
time bin is coloured by its trial: baseline (before the first light) or light
period (after it, during or between lights). Problem trials are left out. With
ISOMAP set, the Isomap manifolds are plotted instead of the Laplacian eigenmaps
ones.
"""
import numpy as np
from os.path import join
import matplotlib.pyplot as plt

from core.config import *
from core.mouse import Mouse
from core.experiment_constants import ExperimentConstants
from analysis.manifold.manifold_analyzer import MAX_TRIALS
from analysis.manifold.manifold_visualizer import visualize_dataset

MICE = OPTO_MICE
REWARDS = ['water', 'food']

ISOMAP = False
if ISOMAP:
    DATA_PATH = join(MANIFOLD_PATH, 'opto_isomap')
    FIGURE_PATH = join(RESULTS_PATH, 'opto_thalamus', 'manifold_isomap', 'manifold_structure_by_time')
    FINAL_ALIAS = 'isomap_final'
    NAME_SUFFIX = '_isomap'
    SPLIT_NAME = 'isomap_binned_clusters_by_trials.npy'
else:
    DATA_PATH = join(MANIFOLD_PATH, 'opto')
    FIGURE_PATH = join(RESULTS_PATH, 'opto_thalamus', 'manifold', 'manifold_structure_by_time')
    FINAL_ALIAS = 'lem_final'
    NAME_SUFFIX = ''
    SPLIT_NAME = 'binned_clusters_by_trials.npy'

plt.rcParams['svg.fonttype'] = 'none'


class ManifoldByTime(ExperimentConstants):
    """Control-day and opto-day manifolds of one mouse, coloured by baseline and light period."""

    def __init__(self, mouse, reward):
        super().__init__()
        self.mouse = mouse
        self.week_data = mouse.week.data_dir_path
        self.reward = reward
        self.days = [day for day in mouse.days if day.name[-1] != 'b']

    def find_analysis_trials(self, day):
        """Positions, among the trials kept in the manifold, of the baseline and light-period trials.

        Only trials up to the last light trigger are used, and problem trials are left out.
        """
        trials_type = day.main_analyzer.fix_opto_trials_classification(
            day, day.load_data_dict()['trials_classification'])
        opto_triggers = np.where(np.array(trials_type) == day.opto_trigger)[0]
        relevant_trials = [v for i, v in enumerate(trials_type)
                           if v != day.opto_trigger and i < opto_triggers[-1]][:MAX_TRIALS]
        baseline = [i for i, v in enumerate(relevant_trials) if v != day.problem and i < opto_triggers[0]]
        light = [i for i, v in enumerate(relevant_trials) if v != day.problem and i >= opto_triggers[0]]

        return baseline, light

    def label_data(self, baseline, light, length_binned_trials):
        """Label of every time bin, light-period trials first: 1 baseline, 2 light period."""
        all_index = np.hstack([light, baseline])
        labeling = []
        for i in all_index:
            if i in baseline:
                labeling.extend([1] * length_binned_trials[i])
            elif i in light:
                labeling.extend([2] * length_binned_trials[i])
        return labeling

    def adjust_size_dataset(self, data_name, baseline, light, length_binned_trials):
        """Time bins of the light-period trials, then of the baseline trials, in the order of label_data."""
        all_indexes = np.hstack([light, baseline])
        reduced_dataset = np.load(join(DATA_PATH, data_name, f'{FINAL_ALIAS}.npy'))
        dataset_indexes = []
        for i in all_indexes:
            start = sum(length_binned_trials[:i])
            dataset_indexes.append(np.arange(start, start + length_binned_trials[i]))
        relevant_indexes = np.hstack(dataset_indexes)
        relevant_dataset = reduced_dataset[:, relevant_indexes]

        return relevant_dataset

    def plot_day(self, day, day_type, light_color, clustered_data):
        """Plot the manifold of one day coloured by baseline and light period."""
        data_name = f'{self.mouse.name}_{day_type}_{self.reward}{NAME_SUFFIX}'
        length_binned_trials = [len(t) for t in clustered_data[day_type]]

        baseline, light = self.find_analysis_trials(day)
        labels = self.label_data(baseline, light, length_binned_trials)
        relevant_dataset = self.adjust_size_dataset(data_name, baseline, light, length_binned_trials)
        color_map = {1: '#9e9d9d', 2: light_color}

        visualize_dataset(relevant_dataset,
                          join(FIGURE_PATH, f'{data_name}.jpg'),
                          variable=labels,
                          color_map=color_map,
                          alpha=0.05)

    def run(self):
        """Plot the control-day and opto-day manifolds."""
        clustered_data = np.load(join(self.week_data, 'manifold', SPLIT_NAME), allow_pickle=True)[()]
        self.plot_day(self.days[1], 'control', '#d4af37', clustered_data)
        self.plot_day(self.days[2], 'opto', '#c91912', clustered_data)


def main():
    """Plot the manifolds of every mouse by baseline and light period, for water and food."""
    for reward in REWARDS:
        week = f'opto_{reward}_week'
        days = f'opto_{reward}_days'
        for mouse_dict in OPTO_MICE:
            if days in mouse_dict:
                mouse = Mouse(mouse_dict, mouse_dict[days], mouse_dict[week])
                ManifoldByTime(mouse, reward).run()
                print(f'finished mouse {mouse.name} {reward}')


if __name__ == '__main__':
    main()
