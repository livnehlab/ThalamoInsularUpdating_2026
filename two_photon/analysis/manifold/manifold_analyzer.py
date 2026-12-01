"""Constants and helpers shared by the manifold scripts of water_food and opto_thalamus.

Holds the parameters of the manifold pipeline (processing folder, normalisation
percentiles, the two Laplacian eigenmaps steps, maximum clusters and trials),
the binning and normalisation of cells, the split of cluster labels into trials,
the cluster occupancy comparison of two sets of trials, and the paired
statistics across mice.
"""
import numpy as np
import pandas as pd
from os.path import join
from itertools import combinations
from scipy.stats import ttest_rel
from statsmodels.stats.multitest import multipletests
from sklearn.metrics.pairwise import cosine_similarity

from core.config import MOUSE_YP79, MOUSE_YP82, MOUSE_YP83, MOUSE_YP84, MOUSE_YP86

# Mice of the water and food consumption experiment used in the manifold analysis
WATER_FOOD_MICE = [MOUSE_YP79, MOUSE_YP82, MOUSE_YP83, MOUSE_YP84, MOUSE_YP86]

# Local folder the manifolds are built in, before being moved to MANIFOLD_PATH
PROCESSING_PATH = r'...\processing'

PERC_MIN = 5
PERC_MAX = 95
LEM_1 = {'method': 'lem', 'ndim': 20, 'knn': .075}
LEM_2 = {'method': 'lem', 'ndim': 6, 'knn': .025}
MAX_CLUSTERS = 15
MAX_TRIALS = 450

# Cluster occupancy similarity: a cluster is compared when it reaches MIN_PEAK in
# one of the two sets, and counts as absent from a set where it stays below MIN_PRESENT
MIN_PEAK = 0.2
MIN_PRESENT = 0.1


def calculate_clusters_distribution(day1, day2):
    """Fraction of trials in each cluster at each time bin, for two sets of trials (one row per trial).

    Both sets are cut to the same number of trials and each to its shortest
    trial, so every trial counts at every time bin. Clusters go from 1 to the
    highest label; -1 is left out.
    """
    n_trials_distribution = min(len(day1), len(day2))
    len_day1 = min([len(day1.iloc[t].dropna()) for t in range(n_trials_distribution)])
    len_day2 = min([len(day2.iloc[t].dropna()) for t in range(n_trials_distribution)])
    n_clusters = int(max(np.nanmax(day1.values), np.nanmax(day2.values)))
    day1_distribution = []
    day2_distribution = []
    for cluster in range(1, n_clusters + 1):
        day1_distribution.append([
            (day1.iloc[:n_trials_distribution, i].value_counts().get(cluster, 0)) / n_trials_distribution
            for i in range(len_day1)])
        day2_distribution.append([
            (day2.iloc[:n_trials_distribution, i].value_counts().get(cluster, 0)) / n_trials_distribution
            for i in range(len_day2)])
    return day1_distribution, day2_distribution


def adjust_different_size_arrays(arrays1, arrays2):
    """Stretch the shorter set of arrays, by linear interpolation, to the length of the other."""
    if len(arrays1[0]) == len(arrays2[0]):
        return arrays1, arrays2
    elif len(arrays1[0]) < len(arrays2[0]):
        new_arrays1 = []
        for array in arrays1:
            new_array = np.interp(np.linspace(0, 1, len(arrays2[0])), np.linspace(0, 1, len(array)), array)
            new_arrays1.append(new_array)
        return new_arrays1, arrays2
    else:
        new_arrays2 = []
        for array in arrays2:
            new_array = np.interp(np.linspace(0, 1, len(arrays1[0])), np.linspace(0, 1, len(array)), array)
            new_arrays2.append(new_array)
        return arrays1, new_arrays2


def clusters_similarity(trials1, trials2):
    """Cosine similarity of the occupancy of each cluster in two sets of trials.

    Returns (cluster index, occupancy 1, occupancy 2, similarity) for every
    cluster reaching MIN_PEAK in one of the sets. An occupancy below
    MIN_PRESENT is set to 0.
    """
    distribution1, distribution2 = calculate_clusters_distribution(trials1, trials2)
    resized1, resized2 = adjust_different_size_arrays(distribution1, distribution2)

    compared = []
    for cluster in range(len(resized1)):
        if max(resized1[cluster]) > MIN_PEAK or max(resized2[cluster]) > MIN_PEAK:
            occupancy1 = resized1[cluster]
            occupancy2 = resized2[cluster]
            if max(occupancy1) < MIN_PRESENT:
                occupancy1 = [0] * len(occupancy1)
            if max(occupancy2) < MIN_PRESENT:
                occupancy2 = [0] * len(occupancy2)
            similarity = cosine_similarity(
                np.array(occupancy1).reshape(1, -1),
                np.array(occupancy2).reshape(1, -1))[0][0]
            compared.append((cluster, occupancy1, occupancy2, similarity))
    return compared


def load_day1_trials(week_data_path):
    """Day-1 clusters of the drank trials and of the ate trials, one row per trial."""
    clusters = np.load(join(week_data_path, 'manifold', 'clusters_by_trials_day1.npy'),
                       allow_pickle=True)[()]['clusters']
    dict_responses = np.load(join(week_data_path, 'rewards_indexes_onsets.npy'), allow_pickle=True)[()]['day_1']
    drank_trials = pd.DataFrame([clusters[i] for i in dict_responses['index_drank']])
    ate_trials = pd.DataFrame([clusters[i] for i in dict_responses['index_ate']])
    return drank_trials, ate_trials


def bin_matrix_manually(matrix, bin_value):
    """Average cells x frames into bins of bin_value frames, dropping the remainder."""
    chunks = np.arange(0, ((matrix.shape[1] - matrix.shape[1] % bin_value) / bin_value))
    list_of_indices_to_bin = [
        np.arange((int(chunk_idx) * bin_value), ((int(chunk_idx) + 1) * bin_value))
        for chunk_idx in chunks]
    binned_matrix = np.transpose(
        np.vstack([np.mean(matrix[:, indices_to_bin], axis=1) for indices_to_bin in list_of_indices_to_bin]))
    return binned_matrix


def normalize_cells(cells):
    """Scale every cell so its PERC_MIN percentile is 0 and its PERC_MAX percentile 1."""
    normalized_cells = []
    for cell in cells:
        perc_cell_min = np.percentile(cell, PERC_MIN)
        perc_cell_max = np.percentile(cell, PERC_MAX)
        normalized_cells.append((cell - perc_cell_min) / (perc_cell_max - perc_cell_min))
    return normalized_cells


def split_by_trials(cluster_labels, trial_lengths, bin_value):
    """Cut the cluster labels of one day into trials.

    trial_lengths is the number of frames of each trial. The frame where each
    trial starts is binned like the manifold, and the labels are cut at the bins
    holding a trial start.
    """
    trials_division_array = np.zeros(sum(trial_lengths))
    for i in np.cumsum(trial_lengths)[:-1]:
        trials_division_array[i] = 1
    chunks = np.arange(0, ((sum(trial_lengths) - sum(trial_lengths) % bin_value) / bin_value))
    list_of_indices_to_bin = [
        np.arange((int(chunk_idx) * bin_value), ((int(chunk_idx) + 1) * bin_value))
        for chunk_idx in chunks]
    binned_division_matrix = [np.max(trials_division_array[indices_to_bin]) for indices_to_bin in
                              list_of_indices_to_bin]

    if len(cluster_labels) != len(binned_division_matrix):
        raise ValueError(
            f'{len(cluster_labels)} cluster labels for {len(binned_division_matrix)} time bins')

    trials_onsets = list(np.where(np.array(binned_division_matrix) == 1)[0])
    trials_onsets.append(len(cluster_labels))
    trials_onsets.insert(0, 0)
    binned_trials = [cluster_labels[trials_onsets[i]: trials_onsets[i + 1]] for i in range(len(trials_onsets) - 1)]
    return binned_trials


def paired_holm_pvalues_onetailed(mice_by_condition, condition_names):
    """One-tailed paired t-tests between all condition pairs, Holm-Bonferroni corrected.

    The same mice are in all conditions. The one-tailed p is the two-tailed p
    halved. Returns a dict keyed by (name_a, name_b) in both orders.
    """
    pairs = list(combinations(range(len(condition_names)), 2))
    raw_p = []
    for i, j in pairs:
        _, p_two_tailed = ttest_rel(mice_by_condition[i], mice_by_condition[j])
        raw_p.append(p_two_tailed / 2)

    _, corrected_p, _, _ = multipletests(raw_p, method='holm')

    p_lookup = {}
    for (i, j), p in zip(pairs, corrected_p):
        a, b = condition_names[i], condition_names[j]
        p_lookup[(a, b)] = p
        p_lookup[(b, a)] = p
    return p_lookup


def format_p(p):
    """p-value as text for a figure title."""
    if np.isnan(p):
        return 'n/a'
    if p < 0.001:
        return 'p<0.001'
    return f'p={p:.3f}'
