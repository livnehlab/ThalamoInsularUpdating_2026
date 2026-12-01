"""Plot how the time is spread over the clusters before and after the first light.

For every mouse of the water and food consumption experiments with optogenetic
inhibition, and for the control day and the opto day, computes the percentage of
time bins in each cluster, over the trials before the first light and over the
trials after it, up to the last light trigger. Problem trials are left out. One
figure per mouse, with the summed difference between before and after (delta)
for each day.
"""
import numpy as np
from os.path import join
import matplotlib.pyplot as plt

from core.config import *
from core.mouse import Mouse
from core.experiment_constants import ExperimentConstants
from analysis.manifold.manifold_analyzer import MAX_TRIALS

REWARDS = ['water', 'food']
CLUSTERS = [-1, 1, 2, 3, 4, 5, 6, 7]

SAVE_PATH = join(RESULTS_PATH, 'opto_thalamus', 'manifold', 'cluster_percentages')

plt.rcParams['svg.fonttype'] = 'none'


class ClusterPercentages(ExperimentConstants):
    """Percentage of time in each cluster before and after the first light, for one mouse."""

    def __init__(self, mouse, reward):
        super().__init__()
        self.mouse = mouse
        self.week_data = mouse.week.data_dir_path
        self.reward = reward
        self.days = [day for day in mouse.days if day.name[-1] != 'b']

    def process_day(self, day, clusters):
        """Cluster percentages before and after the first light on one day, and their delta.

        Only trials kept in the manifold, up to the last light trigger, are used,
        and problem trials are left out.
        """
        trials_type = day.main_analyzer.fix_opto_trials_classification(
            day, day.load_data_dict()['trials_classification'])
        opto_triggers = np.where(np.array(trials_type) == day.opto_trigger)[0]
        filtered_trials = [v for i, v in enumerate(trials_type)
                           if v != day.opto_trigger and i < opto_triggers[-1]][:MAX_TRIALS]
        no_problem_trials = [i for i in range(len(filtered_trials)) if filtered_trials[i] != day.problem]
        before_index = [i for i in no_problem_trials if i < opto_triggers[0]]
        after_index = [i for i in no_problem_trials if i >= opto_triggers[0]]

        before_light = np.hstack([clusters[i] for i in before_index])
        after_light = np.hstack([clusters[i] for i in after_index])
        return self.find_delta_clusters(before_light, after_light)

    def find_delta_clusters(self, before, after):
        """Percentage of time bins in each cluster before and after, and the summed absolute difference."""
        clusters_perc_after = []
        clusters_perc_before = []
        for cluster in CLUSTERS:
            clusters_perc_after.append(len(np.where(after == cluster)[0]) / len(after) * 100)
            clusters_perc_before.append(len(np.where(before == cluster)[0]) / len(before) * 100)

        deltas = round(sum([abs(clusters_perc_after[i] - clusters_perc_before[i])
                            for i in range(len(clusters_perc_after))]), 2)
        return clusters_perc_before, clusters_perc_after, deltas

    def visualize_percentage(self, control, opto):
        """Bar plot of the cluster percentages before and after the first light, one panel per day."""
        titles = ['Control', 'Opto']
        plt.figure(figsize=(20, 15))
        plt.suptitle(f'{self.mouse.name} {self.reward} before VS after light', fontsize=30)

        bins = np.arange(len(CLUSTERS))
        width = 0.4

        for i, day in enumerate([control, opto]):
            plt.subplot(2, 1, i + 1)
            plt.title(f'{titles[i]}- delta: {day[2]}', fontsize=20)
            plt.bar(bins - width / 2, day[0], width=width, color='gray', alpha=0.7, label='before light')
            plt.bar(bins + width / 2, day[1], width=width, color='green', alpha=0.7, label='light')
            plt.xticks(bins, CLUSTERS)
            plt.xticks(fontsize=15)
            plt.yticks(fontsize=15)
            plt.ylabel('Percentage', fontsize=20)
            plt.legend(fontsize=15)

        plt.savefig(join(SAVE_PATH, f'{self.mouse.name}_{self.reward}.svg'))
        plt.close()

    def run(self):
        """Plot the cluster percentages of the control day and the opto day."""
        clusters_trials = np.load(join(self.week_data, 'manifold', 'binned_clusters_by_trials.npy'),
                                  allow_pickle=True)[()]
        control = self.process_day(self.days[1], clusters_trials['control'])
        opto = self.process_day(self.days[2], clusters_trials['opto'])
        self.visualize_percentage(control, opto)


def main():
    """Plot the cluster percentages of every mouse, for water and food."""
    for reward in REWARDS:
        week = f'opto_{reward}_week'
        days = f'opto_{reward}_days'
        for mouse_dict in OPTO_MICE:
            if days in mouse_dict:
                mouse = Mouse(mouse_dict, mouse_dict[days], mouse_dict[week])
                ClusterPercentages(mouse, reward).run()
                print(f'finished mouse {mouse.name} {reward}')


if __name__ == '__main__':
    main()
