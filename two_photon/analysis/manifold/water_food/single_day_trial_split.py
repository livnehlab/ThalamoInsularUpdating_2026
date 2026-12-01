"""Split the day-1 manifold clusters of one mouse into trials.

Called by single_day_manifold_creation once the day-1 manifold is built. Cuts
the cluster labels into trials, saves them to the week folder
(manifold/clusters_by_trials_day1.npy) and plots the drank and ate trials as
heatmaps.
"""
import numpy as np
import pandas as pd
from os.path import join
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

from core.config import *
from core.experiment_constants import ExperimentConstants
from analysis.manifold.manifold_analyzer import split_by_trials
from analysis.manifold.manifold_visualizer import COLOR_MAP, get_cluster_labels

DATA_PATH = join(MANIFOLD_PATH, 'day1')

plt.rcParams['svg.fonttype'] = 'none'


class SingleDayTrialSplit(ExperimentConstants):
    """Day-1 clusters of one mouse, split into trials.

    bin_value is the bin size, in frames, the day-1 manifold was built with.
    """

    def __init__(self, mouse, bin_value):
        super().__init__()
        self.mouse = mouse
        self.week_data = mouse.week.data_dir_path
        self.sec_hz = mouse.days[0].sec_hz
        self.bin_value = bin_value

    def visualize(self, clusters):
        """Plot the clusters of the drank and ate trials as heatmaps, one row per trial."""
        dict_responses = np.load(
            join(self.week_data, 'rewards_indexes_onsets.npy'), allow_pickle=True)[()]['day_1']
        drank_trials = pd.DataFrame([clusters[i] for i in dict_responses['index_drank']])
        ate_trials = pd.DataFrame([clusters[i] for i in dict_responses['index_ate']])
        titles = ['drank', 'ate']

        cue_bin = self.sec_pre_trial * self.sec_hz / self.bin_value
        cue_end_bin = (self.sec_pre_trial + self.cue_duration) * self.sec_hz / self.bin_value

        cmap = ListedColormap([COLOR_MAP[i] for i in sorted(COLOR_MAP.keys())])
        plt.figure(figsize=(30, 18))
        plt.suptitle('Day1 trials', fontsize=30)
        for i, plot in enumerate([drank_trials, ate_trials]):
            plt.subplot(1, 2, i + 1)
            plt.title(titles[i], fontsize=25)
            plt.imshow(plot, cmap=cmap, interpolation='nearest', aspect='auto', vmin=0, vmax=7)
            plt.colorbar(label='Value')
            plt.axvline(x=cue_bin, linewidth=2, color='black', linestyle='--')
            plt.axvline(x=cue_end_bin, linewidth=2, color='black', linestyle='--')
        plt.savefig(join(RESULTS_PATH, 'water_food', 'manifold', 'day1_heatmaps', f'{self.mouse.name}.jpg'))
        plt.close()

    def run(self, trial_lengths):
        """Split, save and plot the day-1 clusters. trial_lengths is the frame count of each trial."""
        data_name = f'{self.mouse.name}_day1'
        cluster_labels = get_cluster_labels(data_name, DATA_PATH)
        clusters = split_by_trials(cluster_labels, trial_lengths, self.bin_value)

        np.save(join(self.week_data, 'manifold', 'clusters_by_trials_day1.npy'), {'clusters': clusters})

        self.visualize(clusters)
