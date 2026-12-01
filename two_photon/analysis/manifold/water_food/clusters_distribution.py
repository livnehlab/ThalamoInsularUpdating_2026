"""Compare how clusters are occupied across trials of the water and food experiment.

For every mouse, and for each pair of conditions, the fraction of trials in each
cluster at each time bin is computed for the two conditions, and compared with a
cosine similarity per cluster. The pairs are water trials of day 1 and the water
day (water-water), food trials of day 3 and the food day (food-food), water
trials of the water day and food trials of the food day (water-food), and water
and food trials of day 1 (water-food day1). Reads the clusters split into trials
by the manifold creation scripts, and compares the pairs across mice.
"""
import numpy as np
from os.path import join
import matplotlib.pyplot as plt

from core.config import *
from core.mouse import Mouse
from core.experiment_constants import ExperimentConstants
from analysis.manifold.water_food.two_days_trial_types import TwoDaysTrialTypes
from analysis.manifold.manifold_analyzer import (
    WATER_FOOD_MICE, clusters_similarity, load_day1_trials, paired_holm_pvalues_onetailed, format_p)

MICE = WATER_FOOD_MICE
DAYS = 'needs_days'
WEEK = 'needs_week'

SAVE_PATH = join(RESULTS_PATH, 'water_food', 'manifold', 'distribution_similarity', 'by_cue')

plt.rcParams['svg.fonttype'] = 'none'


class ClustersDistribution(ExperimentConstants):
    """Cluster occupancy similarity between conditions, for one mouse."""

    def __init__(self, mouse):
        super().__init__()
        self.mouse = mouse
        self.week_data_path = mouse.week.data_dir_path

    def calculate_similarity(self, day1, day2, type_trials):
        """Mean cosine similarity of the cluster occupancy of two sets of trials, with a figure per cluster."""
        compared = clusters_similarity(day1, day2)

        all_clusters_similarity = []
        plt.figure(figsize=(24, 24))
        for i_f, (cluster, occupancy1, occupancy2, similarity) in enumerate(compared, start=1):
            plt.subplot(4, 2, i_f)
            plt.plot(occupancy1)
            plt.plot(occupancy2)
            plt.title(f'{cluster + 1}, {similarity}', fontsize=25)
            all_clusters_similarity.append(similarity)

        plt.suptitle(
            f'{self.mouse.name} {type_trials} clusters similarity: {np.mean(all_clusters_similarity)}', fontsize=30)
        plt.savefig(join(SAVE_PATH, f'{self.mouse.name}_{type_trials}_clusters_similarity.jpg'))
        plt.close()
        return np.mean(all_clusters_similarity)

    def run(self):
        """Similarity of water-water, food-food, water-food and water-food on day 1."""
        process = TwoDaysTrialTypes(self.mouse, do_visualize=False)
        drank1, drank2, ate1, ate2, both_w, both_f = process.run()
        day1_drank, day1_ate = load_day1_trials(self.week_data_path)

        water_similarity = self.calculate_similarity(drank1, drank2, 'water')
        food_similarity = self.calculate_similarity(ate1, ate2, 'food')
        both_similarity = self.calculate_similarity(both_w, both_f, 'both')
        day1_similarity = self.calculate_similarity(day1_drank, day1_ate, 'day1')

        return water_similarity, food_similarity, both_similarity, day1_similarity


def all_mice_visualize(all_mice):
    """Bar plot of the mean similarity of each condition pair across mice, with the tests."""
    mice_by_condition = [[m[c] for m in all_mice] for c in range(len(all_mice[0]))]
    condition_names = ['Water', 'Food', 'Both', 'Day1']

    p_lookup = paired_holm_pvalues_onetailed(mice_by_condition, condition_names)

    plt.figure(figsize=[24, 24])
    plt.suptitle(
        f'All mice clusters similarity (Holm-Bonferroni, one-tailed)\n'
        f'W-F: {format_p(p_lookup[("Water", "Food")])}, '
        f'B-W: {format_p(p_lookup[("Both", "Water")])}, '
        f'B-F: {format_p(p_lookup[("Both", "Food")])}\n'
        f'Day1-B: {format_p(p_lookup[("Day1", "Both")])}, '
        f'Day1-W: {format_p(p_lookup[("Day1", "Water")])}, '
        f'Day1-F: {format_p(p_lookup[("Day1", "Food")])}', size=26)

    conditions = ['water-water', 'food-food', 'water-food', 'water-food day1']
    colors = ['blue', 'red', 'purple', 'mediumorchid']

    for mouse in all_mice:
        plt.plot(conditions, mouse, c='lightgrey')
    mean_values = [np.mean(m) for m in mice_by_condition]
    sem_values = [np.std(m) / np.sqrt(len(m)) for m in mice_by_condition]
    plt.bar(conditions, mean_values, color=colors,
            yerr=sem_values, capsize=10, error_kw={'elinewidth': 2, 'ecolor': 'black', 'capthick': 2})
    plt.ylabel('Mean distribution similarity', fontsize=25)
    plt.ylim([0, 1])
    plt.yticks([0, 0.5, 1], fontsize=20)
    plt.xticks(fontsize=20)

    plt.savefig(join(SAVE_PATH, 'barplot_clusters_similarity.svg'))
    plt.savefig(join(SAVE_PATH, 'barplot_clusters_similarity.jpg'))
    plt.close()


def main():
    """Compare the cluster occupancy of every mouse, then across mice."""
    all_mice_similarities = []
    for mouse_dict in MICE:
        if DAYS in mouse_dict:
            mouse = Mouse(mouse_dict, mouse_dict[DAYS], mouse_dict[WEEK])
            process = ClustersDistribution(mouse)
            all_mice_similarities.append(process.run())
            print(f'finished mouse {mouse.name}')
    all_mice_visualize(all_mice_similarities)


if __name__ == '__main__':
    main()
