"""Split the two-day manifold clusters of one mouse into trials.

Called by two_days_manifold_creation once the three two-day manifolds are built.
Cuts the cluster labels of each manifold into trials, day by day, and saves them
to the week folder (manifold/binned_clusters_by_trials.npy), where
two_days_trial_types reads them.
"""
import numpy as np
from os.path import join

from core.config import *
from core.experiment_constants import ExperimentConstants
from analysis.manifold.manifold_analyzer import split_by_trials
from analysis.manifold.manifold_visualizer import get_cluster_labels

DATA_PATH = join(MANIFOLD_PATH, 'water_food')


class TwoDaysTrialSplit(ExperimentConstants):
    """Two-day clusters of one mouse, split into trials.

    bin_value is the bin size, in frames, the two-day manifolds were built with.
    """

    def __init__(self, mouse, bin_value):
        super().__init__()
        self.mouse = mouse
        self.week_data = mouse.week.data_dir_path
        self.bin_value = bin_value

    def clusters_by_days(self, data_name, days_trial_lengths):
        """Split the clusters of one two-day manifold into the trials of each day.

        days_trial_lengths holds, for each of the two days, the frame count of
        each trial kept in the manifold.
        """
        cluster_labels = get_cluster_labels(data_name, DATA_PATH)

        start = 0
        all_trials = []
        for trial_lengths in days_trial_lengths:
            length_binned_day = sum(trial_lengths) // self.bin_value
            relevant_cluster_labels = cluster_labels[start: start + length_binned_day]
            all_trials.append(split_by_trials(relevant_cluster_labels, trial_lengths, self.bin_value))
            start += length_binned_day

        if len(cluster_labels) != start:
            raise ValueError(f'{data_name}: {len(cluster_labels)} cluster labels for {start} time bins')
        return all_trials

    def run(self, water_lengths, food_lengths, both_lengths):
        """Split and save the clusters of the water, food and water-food manifolds."""
        clusters_water = self.clusters_by_days(f'{self.mouse.name}_water_water', water_lengths)
        clusters_food = self.clusters_by_days(f'{self.mouse.name}_food_food', food_lengths)
        clusters_both = self.clusters_by_days(f'{self.mouse.name}_water_food', both_lengths)

        clusters_dict = {
            'water1': clusters_water[0],
            'water2': clusters_water[1],
            'food1': clusters_food[0],
            'food2': clusters_food[1],
            'both1': clusters_both[0],
            'both2': clusters_both[1]
        }
        np.save(join(self.week_data, 'manifold', 'binned_clusters_by_trials.npy'), clusters_dict)
