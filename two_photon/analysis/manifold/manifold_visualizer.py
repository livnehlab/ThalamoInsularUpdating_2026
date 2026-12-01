"""Plotting helpers shared by the manifold scripts of water_food and opto_thalamus.

Plots a reduced dataset as scatter plots of pairs of its dimensions, each time
point coloured by a label (its cluster, its day, its light phase), and loads the
cluster labels saved by internal.process_cluster_map.
"""
import pickle
import itertools
import numpy as np
from os import listdir
from os.path import join
import matplotlib.pyplot as plt

# Colour of each cluster label; -1 marks the time points left out of the clustering
COLOR_MAP = {-1: '#5E4FA2', 1: '#48A0B2',
             2: '#A1D9A4', 3: '#EDF7A3',
             4: '#FEE899', 5: '#FBA45C',
             6: '#E25249', 7: '#9E0142'}

# Subplot grid (rows, columns) for each number of dimensions, to show every pair of them
GRID_BY_DIMS = {2: [1, 2], 3: [1, 3], 4: [3, 2], 5: [5, 2], 6: [5, 3], 7: [7, 3], 8: [7, 4], 9: [9, 4],
                10: [6, 5]}


def _get_color_variable(variable, color_map):
    """Colour of every time point, from its label in variable. Labels missing from color_map are gray."""
    keys = np.array([x for x in color_map.keys()])
    # Labels start at -1, so shift them to be used as indices
    shift = np.min(keys)
    keys = keys - shift
    corrected_var = np.array(variable) - shift

    final_color_map = np.repeat('#606060', np.max(keys) + 1)
    values = np.array([color_map[x] for x in color_map.keys()])

    final_color_map[keys] = values

    return final_color_map[corrected_var]


def visualize_dataset(mat, save_path, variable=None, color_map=None, alpha=0.3):
    """Scatter plot of every pair of dimensions of mat, coloured by variable through color_map."""
    if variable is not None and color_map is not None:
        color = _get_color_variable(variable, color_map)
    else:
        color = '#606060'

    dim = mat.shape[0]

    num_rows = GRID_BY_DIMS[dim][0]
    num_cols = GRID_BY_DIMS[dim][1]

    all_planes = [x for x in itertools.combinations(range(0, dim), 2)]

    fig, axs = plt.subplots(num_rows, num_cols, figsize=(12, 15))

    plane_counter = 0
    for i in range(num_rows):
        for j in range(num_cols):
            dim1 = all_planes[plane_counter][0]
            dim2 = all_planes[plane_counter][1]
            plane_counter += 1

            ax = axs[i, j]
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.spines['bottom'].set_visible(False)
            ax.spines['left'].set_visible(False)

            ax.get_xaxis().set_ticks([])
            ax.get_yaxis().set_ticks([])
            ax.scatter(mat[dim1, :], mat[dim2, :], alpha=alpha, color=color, rasterized=True)
            ax.set_xlabel(f'Dim {dim1}')
            ax.set_ylabel(f'Dim {dim2}')

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def visualize_specific_dimension(mat, save_path, dim1, dim2, variable=None, color_map=None, alpha=0.3):
    """Scatter plot of dimensions dim1 and dim2 of mat, coloured by variable through color_map."""
    color = _get_color_variable(variable, color_map)

    fig, ax = plt.subplots(figsize=(12, 12))
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['bottom'].set_visible(False)
    ax.spines['left'].set_visible(False)

    ax.get_xaxis().set_ticks([])
    ax.get_yaxis().set_ticks([])
    ax.scatter(mat[dim1, :], mat[dim2, :], alpha=alpha, color=color, s=100)
    ax.set_xlabel(f'Dim {dim1}')
    ax.set_ylabel(f'Dim {dim2}')

    plt.savefig(save_path)
    plt.close()


def get_cluster_labels(data_name, dir_path):
    """Cluster label of every time point of a dataset, from its saved cluster map.

    Raises an error if a label has no colour in COLOR_MAP: the heatmaps and
    cluster lists of the analysis scripts assume labels -1 to 7.
    """
    cluster_map_path = join(dir_path, data_name, 'cluster_map', listdir(join(dir_path, data_name, 'cluster_map'))[0])
    with open(cluster_map_path, 'rb') as f:
        cluster_map = pickle.load(f)
    cluster_labels = cluster_map['cluster_labels']

    unknown = set(cluster_labels) - set(COLOR_MAP)
    if unknown:
        raise ValueError(f'{data_name}: cluster labels {sorted(unknown)} are outside {sorted(COLOR_MAP)}')

    return cluster_labels
