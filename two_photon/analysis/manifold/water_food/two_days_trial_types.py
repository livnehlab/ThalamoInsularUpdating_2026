"""Two-day manifold clusters of one mouse, by trial type.

Reads the clusters split into trials by two_days_trial_split and selects the
drank and ate trials of each two-day manifold. Called by
two_days_manifold_creation, which plots them as heatmaps, and used as a loader by
clusters_distribution and transition_similarity.
"""
import numpy as np
import pandas as pd
from os.path import join
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

from core.config import *
from core.experiment_constants import ExperimentConstants
from analysis.manifold.manifold_visualizer import COLOR_MAP

plt.rcParams['svg.fonttype'] = 'none'


class TwoDaysTrialTypes(ExperimentConstants):
    """Drank and ate trials of the three two-day manifolds of one mouse.

    bin_value is the bin size, in frames, the two-day manifolds were built with.
    Only needed when plotting.
    """

    def __init__(self, mouse, do_visualize=True, bin_value=None):
        super().__init__()
        self.mouse = mouse
        self.week_data = mouse.week.data_dir_path
        self.sec_hz = mouse.days[0].sec_hz
        self.bin_value = bin_value
        self.do_visualize = do_visualize

    def select_trials_by_index(self, dict_responses, clusters_trials):
        """Drank and ate trials of one day, skipping trials cut from the manifold."""
        max_len = len(clusters_trials)
        drank_clusters = [clusters_trials[i] for i in dict_responses['index_drank'] if i < max_len]
        ate_clusters = [clusters_trials[i] for i in dict_responses['index_ate'] if i < max_len]
        return pd.DataFrame(drank_clusters), pd.DataFrame(ate_clusters)

    def trials_by_type(self, responses1, responses2, clusters1, clusters2):
        """Drank and ate trials of both days of one manifold."""
        day1_drank, day1_ate = self.select_trials_by_index(responses1, clusters1)
        day2_drank, day2_ate = self.select_trials_by_index(responses2, clusters2)
        return day1_drank, day1_ate, day2_drank, day2_ate

    def visualize(self, drank1, drank2, ate1, ate2, both_w, both_f):
        """Plot the clusters of each trial type as heatmaps, one row per trial."""
        all_plots = [drank1, drank2, ate1, ate2, both_w, both_f]
        all_names = ['drank_A', 'drank_B', 'ate_A', 'ate_B', 'both_A', 'both_B']

        cue_bin = self.sec_pre_trial * self.sec_hz / self.bin_value
        cue_end_bin = (self.sec_pre_trial + self.cue_duration) * self.sec_hz / self.bin_value

        cmap = ListedColormap([COLOR_MAP[i] for i in sorted(COLOR_MAP.keys())])
        plt.figure(figsize=(24, 24))
        plt.suptitle('Rewards trials')
        for i in range(len(all_names)):
            plt.subplot(3, 2, i + 1)
            plt.title(all_names[i])
            plt.imshow(all_plots[i], cmap=cmap, interpolation='nearest', aspect='auto', vmin=0, vmax=7)
            plt.colorbar(label='Value')
            plt.axvline(x=cue_bin, linewidth=2, color='black', linestyle='--')
            plt.axvline(x=cue_end_bin, linewidth=2, color='black', linestyle='--')
        plt.savefig(join(RESULTS_PATH, 'water_food', 'manifold', 'heatmaps', f'{self.mouse.name}.svg'))
        plt.close()

    def run(self):
        """Return the drank and ate trials of each manifold, and plot them if asked."""
        clusters_dict = np.load(join(self.week_data, 'manifold', 'binned_clusters_by_trials.npy'), allow_pickle=True)[()]
        dict_responses = np.load(join(self.week_data, 'rewards_indexes_onsets.npy'), allow_pickle=True)[()]

        drank1, _, drank2, _ = self.trials_by_type(
            dict_responses['day_1'], dict_responses['day_2'], clusters_dict['water1'], clusters_dict['water2'])
        _, ate1, _, ate2 = self.trials_by_type(
            dict_responses['day_3'], dict_responses['day_4'], clusters_dict['food1'], clusters_dict['food2'])
        both_w, _, _, both_f = self.trials_by_type(
            dict_responses['day_2'], dict_responses['day_4'], clusters_dict['both1'], clusters_dict['both2'])

        if self.do_visualize:
            self.visualize(drank1, drank2, ate1, ate2, both_w, both_f)
        return drank1, drank2, ate1, ate2, both_w, both_f
