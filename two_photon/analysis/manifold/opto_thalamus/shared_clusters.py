"""Count the clusters shared before and after the first light, on the control and opto days.

For every mouse of the water and food consumption experiments with optogenetic
inhibition, and for the control day and the opto day, finds the clusters that
are relevant before the first light and after it, up to the last light trigger.
A cluster is relevant in a set of trials when it appears in more than
MIN_TRIALS_FRACTION of the trials and in more than MIN_BINS_FRACTION of the time
bins. Counts the clusters relevant both before and after, and compares the count
of the control and opto days across mice. With ISOMAP set, the Isomap manifolds
are used instead of the Laplacian eigenmaps ones.
"""
import numpy as np
from os.path import join
import matplotlib.pyplot as plt
from scipy.stats import ttest_rel

from core.config import *
from core.mouse import Mouse
from core.experiment_constants import ExperimentConstants
from analysis.manifold.manifold_analyzer import MAX_TRIALS

REWARDS = ['water', 'food']
CLUSTERS = [-1, 1, 2, 3, 4, 5, 6, 7]

ISOMAP = False
if ISOMAP:
    SAVE_PATH = join(RESULTS_PATH, 'opto_thalamus', 'manifold_isomap', 'clusters_per_phase')
    SPLIT_NAME = 'isomap_binned_clusters_by_trials.npy'
else:
    SAVE_PATH = join(RESULTS_PATH, 'opto_thalamus', 'manifold', 'clusters_per_phase')
    SPLIT_NAME = 'binned_clusters_by_trials.npy'

MIN_TRIALS_FRACTION = 0.05
MIN_BINS_FRACTION = 0.025

plt.rcParams['svg.fonttype'] = 'none'


class SharedClusters(ExperimentConstants):
    """Clusters shared before and after the first light, on the control and opto days of one mouse."""

    def __init__(self, mouse, reward):
        super().__init__()
        self.mouse = mouse
        self.week_data = mouse.week.data_dir_path
        self.reward = reward
        self.days = [day for day in mouse.days if day.name[-1] != 'b']

    def process_day(self, day, clusters):
        """Number of clusters shared before and after the first light on one day.

        Only trials kept in the manifold, up to the last light trigger, are used,
        and problem trials are left out.
        """
        trials_type = day.main_analyzer.fix_opto_trials_classification(
            day, day.load_data_dict()['trials_classification'])
        opto_triggers = np.where(np.array(trials_type) == day.opto_trigger)[0]
        filtered_trials = np.array(
            [v for i, v in enumerate(trials_type) if v != day.opto_trigger and i < opto_triggers[-1]][:MAX_TRIALS])
        relevant_trials = [i for i in range(len(filtered_trials)) if filtered_trials[i] != day.problem]
        no_light = [i for i in relevant_trials if i < opto_triggers[0]]
        light = [i for i in relevant_trials if i >= opto_triggers[0]]

        return self.find_shared_clusters(no_light, light, clusters)

    def find_relevant_clusters(self, clusters_trials):
        """Clusters in more than MIN_TRIALS_FRACTION of the trials and MIN_BINS_FRACTION of the time bins."""
        n_trials = len(clusters_trials)
        full_day = np.hstack(clusters_trials)
        relevant_clusters = []
        for cluster in CLUSTERS:
            percent_trials = len([i for i in range(n_trials) if cluster in clusters_trials[i]]) / n_trials
            count_day = len(np.where(full_day == cluster)[0]) / len(full_day)
            if percent_trials > MIN_TRIALS_FRACTION and count_day > MIN_BINS_FRACTION:
                relevant_clusters.append(cluster)
        return relevant_clusters

    def find_shared_clusters(self, no_light, light, clusters_trials):
        """Number of clusters relevant both before and after the first light."""
        light_clusters = self.find_relevant_clusters([clusters_trials[i] for i in light])
        no_light_clusters = self.find_relevant_clusters([clusters_trials[i] for i in no_light])
        shared_light_cluster = len([i for i in CLUSTERS if i in no_light_clusters and i in light_clusters])
        return shared_light_cluster

    def run(self):
        """Number of shared clusters on the control day and on the opto day."""
        clusters_trials = np.load(join(self.week_data, 'manifold', SPLIT_NAME), allow_pickle=True)[()]
        control_shared = self.process_day(self.days[1], clusters_trials['control'])
        opto_shared = self.process_day(self.days[2], clusters_trials['opto'])
        return control_shared, opto_shared


def summary_clusters(all_mice, reward):
    """Bar plot of the shared clusters of the control and opto days across mice, with a paired t-test."""
    control_values = [mouse[0] for mouse in all_mice]
    opto_values = [mouse[1] for mouse in all_mice]

    control_shared = np.mean(control_values)
    opto_shared = np.mean(opto_values)

    sem_control = np.std(control_values) / np.sqrt(len(control_values))
    sem_opto = np.std(opto_values) / np.sqrt(len(opto_values))

    ttest = round(ttest_rel(control_values, opto_values)[1], 4)

    plt.figure(figsize=(15, 15))
    plt.suptitle(f'Summary {reward} shared clusters: {ttest}', fontsize=30)

    plt.bar(['control', 'opto'], [control_shared, opto_shared], color=['gray', 'darkred'],
            yerr=[sem_control, sem_opto], capsize=10, error_kw={'elinewidth': 2, 'capthick': 2})
    for mouse in all_mice:
        plt.plot(['control', 'opto'], [mouse[0], mouse[1]], color='black', alpha=0.5)
    plt.yticks([0, 3, 6], fontsize=15)
    plt.xticks(fontsize=20)
    plt.ylim(0, 9)

    plt.savefig(join(SAVE_PATH, f'summary_{reward}.jpg'))
    plt.savefig(join(SAVE_PATH, f'summary_{reward}.svg'))
    plt.close()


def main():
    """Count the shared clusters of every mouse, and compare control and opto days, for water and food."""
    for reward in REWARDS:
        shared_clusters = []
        week = f'opto_{reward}_week'
        days = f'opto_{reward}_days'
        for mouse_dict in OPTO_MICE:
            if days in mouse_dict:
                mouse = Mouse(mouse_dict, mouse_dict[days], mouse_dict[week])
                shared_clusters.append(SharedClusters(mouse, reward).run())
                print(f'finished mouse {mouse.name} {reward}')

        summary_clusters(shared_clusters, reward)


if __name__ == '__main__':
    main()
