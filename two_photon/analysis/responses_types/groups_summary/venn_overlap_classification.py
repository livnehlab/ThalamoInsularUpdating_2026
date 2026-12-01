"""Overlap between the thirsty and the hungry day, for every response type group.

For every group, the cells in it only on the thirsty day, only on the hungry
day, and on both, for every mouse of the cell types experiment. Plotted as
Venn diagrams with the cells of all mice pooled, and as a bar plot of each
mouse's share of the group's cells in each part. Reads
cell_types_classification.npy from the classification. Part of
responses_types/groups_summary.
"""
import numpy as np
from os.path import join
import matplotlib.pyplot as plt
from matplotlib_venn import venn2

from core.config import *
from core.mouse import Mouse

plt.rcParams['svg.fonttype'] = 'none'

DAYS = 'cell_types_days'
WEEK = 'cell_types_week'

PATH = join(RESULTS_PATH, 'responses_types', 'venn', 'from_total_cells')
TITLES = ['consummatory\nactions', 'consumption', 'predictions', 'nothing', 'general PE', 'enhanced PE',
          'suppressed PE', 'specific PE', 'signed PE']


def find_mutual_cells(class_dict, cell_type, is_pe=False):
    """Number of cells of one group only on the thirsty day, only on the hungry day, and on both."""
    if is_pe:
        water = class_dict[f'water_{cell_type}_prediction_errors']
        food = class_dict[f'food_{cell_type}_prediction_errors']
    else:
        water = class_dict[f'water_{cell_type}']
        food = class_dict[f'food_{cell_type}']
    mutual = len([i for i in water if i in food])
    only_water = len([1 for i in water if i not in food])
    only_food = len([1 for i in food if i not in water])
    return [only_water, only_food, mutual]


def mouse_overlaps(mouse):
    """The thirsty and hungry day overlap of every group of one mouse, in the order of TITLES."""
    classification_dict = np.load(join(
        mouse.week.data_dir_path, 'cell_types_classification.npy'), allow_pickle=True)[()]

    venn_values = []
    for cell_type in ['licks', 'consumption', 'predictions', 'nothing']:
        venn_values.append(find_mutual_cells(classification_dict, cell_type))
    for cell_type in ['general', 'enhanced', 'suppressed', 'specific', 'signed']:
        venn_values.append(find_mutual_cells(classification_dict, cell_type, is_pe=True))
    return venn_values


def to_percentages(counts):
    """A group's counts as a percentage of its cells on either day, NaN when the group is empty."""
    n_cells = sum(counts)
    if n_cells > 0:
        return [c / n_cells * 100 for c in counts]
    return [np.nan] * len(counts)


def visualize_venn_diagrams(venn_values):
    """One Venn diagram per group, the cells of all mice pooled."""
    plt.figure(figsize=(21, 21))
    plt.suptitle('Mutual responses all mice', fontsize=30)

    for i in range(len(TITLES)):
        plt.subplot(3, 3, i + 1)
        plt.title(TITLES[i], fontsize=20)
        mice_cell_type = [mouse[i] for mouse in venn_values]
        n_cells_conditions = [sum([mouse[part] for mouse in mice_cell_type]) for part in range(3)]
        n_cells = sum(n_cells_conditions)
        percentile = [round(d / n_cells * 100) for d in n_cells_conditions]
        venn = venn2(subsets=percentile, set_labels=('Water cells', 'Food cells'), alpha=1)
        venn.get_patch_by_id('10').set_color('blue')
        venn.get_patch_by_id('01').set_color('red')
        if venn.get_patch_by_id('11'):
            venn.get_patch_by_id('11').set_color('purple')

        for text in venn.set_labels:
            text.set_fontsize(14)
        for text in venn.subset_labels:
            if text:
                text.set_fontsize(16)

    plt.savefig(join(PATH, 'venn_all_mice_percentile.jpg'))
    plt.savefig(join(PATH, 'venn_all_mice_percentile.svg'))
    plt.close()


def visualize_bar_plot(mice):
    """Mean and single mouse share of each group's cells only on water, only on food, and on both."""
    bars_per_group = 3
    groups_names = ['water', 'food', 'mutual']
    colors = ['blue', 'red', 'purple']
    n_mice = len(mice)
    conditions_groups = [[m[c] for m in mice] for c in range(len(mice[0]))]
    mean_values = [np.nanmean(c) for c in conditions_groups]
    num_groups = int(len(mean_values) / bars_per_group)
    bar_width = 0.2
    bar_positions = [np.arange(num_groups) + bar_width * i for i in range(bars_per_group)]

    fig, ax = plt.subplots(figsize=[21, 12])
    plt.suptitle('All mice mutual water-food cells', size=20)

    for i in range(bars_per_group):
        ax.bar(bar_positions[i], mean_values[i::bars_per_group], width=bar_width, label=groups_names[i],
               color=colors[i])

    for i in range(bars_per_group):
        for j in range(num_groups):
            x_pos = bar_positions[i][j]
            y_vals = conditions_groups[i + j * bars_per_group]
            ax.scatter([x_pos] * n_mice, y_vals, color='black', zorder=5)

    ax.set_ylabel('% cells in group', fontsize=14)
    ax.set_xticks(np.arange(num_groups) + bar_width)
    ax.set_xticklabels(TITLES, fontsize=15)
    plt.legend()

    plt.savefig(join(PATH, 'summary_barplot_mutual.svg'))
    plt.savefig(join(PATH, 'summary_barplot_mutual.jpg'))
    plt.close()


def print_groups_mean_std(classification_dicts):
    """Print mean ± std (across mice) of cells per mouse: consummatory + consumption + predictions, and all PEs."""
    for response_type in ['water', 'food']:
        action_prediction = []
        prediction_errors = []
        for d in classification_dicts:
            cells = set()
            for cell_type in ['licks', 'consumption', 'predictions']:
                cells.update(np.asarray(d[f'{response_type}_{cell_type}']).astype(int))
            action_prediction.append(len(cells))

            pe_cells = set()
            for cell_type in ['general', 'enhanced', 'suppressed', 'specific', 'signed']:
                pe_cells.update(np.asarray(d[f'{response_type}_{cell_type}_prediction_errors']).astype(int))
            prediction_errors.append(len(pe_cells))

        print(f'{response_type}: consummatory actions + consumption + prediction: '
              f'{np.mean(action_prediction):.0f} ± {np.std(action_prediction):.0f} '
              f'(cells per mouse, n = {len(classification_dicts)} mice)')
        print(f'{response_type}: all prediction errors: '
              f'{np.mean(prediction_errors):.0f} ± {np.std(prediction_errors):.0f} '
              f'(cells per mouse, n = {len(classification_dicts)} mice)')


def main():
    """Collect the overlaps of every mouse and plot the Venn diagrams and the bar plot."""
    venn_values = []
    classification_dicts = []
    for mouse_dict in CELL_TYPES_MICE:
        mouse = Mouse(mouse_dict, mouse_dict[DAYS], mouse_dict[WEEK])
        venn_values.append(mouse_overlaps(mouse))
        classification_dicts.append(np.load(join(
            mouse.week.data_dir_path, 'cell_types_classification.npy'), allow_pickle=True)[()])
        print(f'finished {mouse.name}')
    print_groups_mean_std(classification_dicts)
    visualize_venn_diagrams(venn_values)
    visualize_bar_plot([np.hstack([to_percentages(group) for group in mouse]) for mouse in venn_values])


if __name__ == '__main__':
    main()
