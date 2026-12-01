"""Compare cluster transitions across trials of the water and food experiment.

For every mouse, and for each pair of conditions, the transitions between
clusters from one time bin to the next are counted over the trials of each
condition, and the two transition matrices are compared with a Pearson
correlation. The pairs are the same as in clusters_distribution: water-water,
food-food, water-food, and water-food on day 1. The pairs are then compared
across mice.
"""
import numpy as np
import pandas as pd
from os.path import join
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import pearsonr

from core.config import *
from core.mouse import Mouse
from core.experiment_constants import ExperimentConstants
from analysis.manifold.water_food.two_days_trial_types import TwoDaysTrialTypes
from analysis.manifold.manifold_analyzer import WATER_FOOD_MICE, load_day1_trials, paired_holm_pvalues_onetailed, format_p

MICE = WATER_FOOD_MICE
DAYS = 'needs_days'
WEEK = 'needs_week'

SAVE_PATH = join(RESULTS_PATH, 'water_food', 'manifold', 'cluster_transition_dynamics', 'by_cue')

CLUSTERS = [-1, 1, 2, 3, 4, 5, 6, 7]
MIN_TRANSITIONS = 3

plt.rcParams['svg.fonttype'] = 'none'


class TransitionSimilarity(ExperimentConstants):
    """Cluster transition similarity between conditions, for one mouse."""

    def __init__(self, mouse):
        super().__init__()
        self.mouse = mouse
        self.week_data_path = mouse.week.data_dir_path

    @staticmethod
    def truncate_colormap(cmap, minval=0.2, maxval=1.0, n=256):
        """Colormap restricted to the minval-maxval part of cmap."""
        new_cmap = LinearSegmentedColormap.from_list(
            f'trunc({cmap.name},{minval:.2f},{maxval:.2f})',
            cmap(np.linspace(minval, maxval, n)))
        return new_cmap

    def compute_transition_matrix(self, df, n_trials):
        """Transition matrix of the first n_trials trials, rows 'from' and columns 'to'.

        All trials are cut to the shortest one. Counts below MIN_TRANSITIONS and
        the diagonal are set to 0, and the matrix is divided by its largest value.
        """
        value_to_index = {v: i for i, v in enumerate(CLUSTERS)}
        n_states = len(CLUSTERS)
        transition_counts = np.zeros((n_states, n_states))

        max_length = min([len(df.iloc[row].dropna()) for row in range(min(n_trials, df.shape[0]))])
        filtered_df = df.iloc[:n_trials, :max_length]

        unknown = set(filtered_df.values.flatten()) - set(CLUSTERS)
        if unknown:
            raise ValueError(f'{self.mouse.name}: clusters {sorted(unknown)} are not in CLUSTERS')

        for row in range(filtered_df.shape[0]):
            sequence = filtered_df.iloc[row].tolist()
            for i in range(len(sequence) - 1):
                from_state = value_to_index[sequence[i]]
                to_state = value_to_index[sequence[i + 1]]
                transition_counts[from_state, to_state] += 1

        transition_counts[transition_counts < MIN_TRANSITIONS] = 0
        np.fill_diagonal(transition_counts, 0)

        max_value = transition_counts.max()
        if max_value > 0:
            transition_counts = transition_counts / max_value

        return pd.DataFrame(transition_counts, index=CLUSTERS, columns=CLUSTERS)

    def visualize_transition_matrix(self, dfs, similarities):
        """Plot the eight transition matrices of the mouse, with the similarity of each pair."""
        title = ['drank1', 'drank2', 'ate1', 'ate2', 'both_w', 'both_f', 'day1_w', 'day1_f']
        gray_r_trunc = self.truncate_colormap(plt.cm.gray_r, 0.2, 1.0)

        plt.figure(figsize=(30, 21))
        plt.suptitle(
            f'{self.mouse.name} clusters transition dynamic\nwater: {similarities[0]}, '
            f'food: {similarities[1]}, both: {similarities[2]}, day1: {similarities[3]}', size=30)
        for i in range(len(dfs)):
            ax = plt.subplot(2, 4, i + 1)
            plt.title(title[i], fontsize=25)
            im = ax.imshow(dfs[i], cmap=gray_r_trunc, vmax=1, aspect='equal', interpolation='nearest',
                           rasterized=True)
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            plt.xticks(np.arange(len(CLUSTERS)), np.array(CLUSTERS), fontsize=20)
            plt.yticks(np.arange(len(CLUSTERS)), np.array(CLUSTERS), fontsize=20)
            plt.ylabel('From', fontsize=25)
            plt.xlabel('To', fontsize=25)
        plt.savefig(join(SAVE_PATH, f'{self.mouse.name}.jpg'))
        plt.close()

    def pearson_test(self, df1, df2):
        """Pearson correlation of two transition matrices, over all their entries."""
        df1_flat = df1.values.flatten().astype(float)
        df2_flat = df2.values.flatten().astype(float)

        corr, _ = pearsonr(df1_flat, df2_flat)
        return round(corr, 3)

    def save_matrices(self, matrices):
        """Save the eight transition matrices that are compared, as text."""
        names = ['water_d1', 'water_d2', 'food_a1', 'food_a2', 'waterfood_bw', 'waterfood_bf',
                 'sameday_d1w', 'sameday_d1f']
        out_path = join(SAVE_PATH, f'{self.mouse.name}_matrices.txt')
        with open(out_path, 'w') as f:
            for name, df in zip(names, matrices):
                f.write(f'### {name} ###\n')
                f.write(df.to_csv())
                f.write('\n')

    def run(self):
        """Similarity of water-water, food-food, water-food and water-food on day 1."""
        process = TwoDaysTrialTypes(self.mouse, do_visualize=False)
        d1, d2, a1, a2, bw, bf = process.run()
        d1_w, d1_f = load_day1_trials(self.week_data_path)
        n_trials = np.hstack([[min(len(p1), len(p2))] * 2 for p1, p2 in [[d1, d2], [a1, a2], [bw, bf], [d1_w, d1_f]]])

        matrices = [self.compute_transition_matrix(m, n_trials[i])
                    for i, m in enumerate([d1, d2, a1, a2, bw, bf, d1_w, d1_f])]
        self.save_matrices(matrices)
        drank1, drank2, ate1, ate2, both_w, both_f, day1_w, day1_f = matrices

        water_corr = self.pearson_test(drank1, drank2)
        food_corr = self.pearson_test(ate1, ate2)
        both_corr = self.pearson_test(both_w, both_f)
        day1_corr = self.pearson_test(day1_w, day1_f)

        self.visualize_transition_matrix(matrices, [water_corr, food_corr, both_corr, day1_corr])
        return np.array([water_corr, food_corr, both_corr, day1_corr])


def all_mice_visualize(all_mice):
    """Bar plot of the mean similarity of each condition pair across mice, with the tests."""
    mice_by_condition = [[m[c] for m in all_mice] for c in range(len(all_mice[0]))]
    condition_names = ['Water', 'Food', 'Both', 'Day1']

    p_lookup = paired_holm_pvalues_onetailed(mice_by_condition, condition_names)

    plt.figure(figsize=(24, 24))
    plt.suptitle(
        f'All mice pearson similarity (Holm-Bonferroni, one-tailed)\n'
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
    plt.ylabel('Similarity (Pearson r)', fontsize=25)
    plt.ylim([-1, 1])
    plt.xticks(fontsize=20)
    plt.yticks(fontsize=20)

    plt.savefig(join(SAVE_PATH, 'barplot_pearson_similarity.svg'))
    plt.close()


def main():
    """Compare the cluster transitions of every mouse, then across mice."""
    all_mice_similarities = []
    for mouse_dict in MICE:
        if DAYS in mouse_dict:
            mouse = Mouse(mouse_dict, mouse_dict[DAYS], mouse_dict[WEEK])
            process = TransitionSimilarity(mouse)
            all_mice_similarities.append(process.run())
            print(f'finished mouse {mouse.name}')
    all_mice_visualize(all_mice_similarities)


if __name__ == '__main__':
    main()
