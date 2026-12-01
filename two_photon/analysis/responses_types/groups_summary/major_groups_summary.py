"""Bar plot and Venn diagram of the two major groups across all mice.

The two major groups are the consummatory action cells (licks and
consumption) and the prediction cells (predictions and all prediction error
groups); a cell can be in both. The bar plot shows, for every mouse of the
cell types experiment, the percentage of responsive cells (all cells but those
with no response or an expected reward response) in each group, on the
thirsty and on the hungry day. The Venn diagram pools the cells of all mice
and shows how the two groups overlap, as a percentage of the cells in either.
Descriptive only, no test. Reads cell_types_classification.npy from the
classification. Part of responses_types/groups_summary.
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

PATH = join(RESULTS_PATH, 'responses_types', 'summary_barplots')
VENN_PATH = join(RESULTS_PATH, 'responses_types', 'venn')


def major_groups(index_dict, response_type):
    """The consummatory action cells and the prediction cells of one day."""
    prediction_errors = list(set(np.hstack([
        index_dict[f'{response_type}_{cell_type}_prediction_errors'] for cell_type in
        ['general', 'enhanced', 'suppressed', 'specific', 'signed']]).astype(int)))

    consummatory_actions = np.hstack([index_dict[f'{response_type}_licks'],
                                      index_dict[f'{response_type}_consumption']])
    prediction_responses = list(set(np.hstack([index_dict[f'{response_type}_predictions'], prediction_errors])))
    return consummatory_actions, prediction_responses


def major_group_percentages(index_dict, response_type):
    """Percentage of responsive cells in each major group, on one day."""
    n_cells = index_dict['n_cells'] - len(index_dict[f'{response_type}_nothing']) - len(
        index_dict[f'{response_type}_expected_rewards'])
    consummatory_actions, prediction_responses = major_groups(index_dict, response_type)
    return [len(consummatory_actions) / n_cells * 100, len(prediction_responses) / n_cells * 100]


def overlap_counts(index_dict, response_type):
    """Cells only in the consummatory group, only in the prediction group, and in both, on one day."""
    consummatory_actions, prediction_responses = major_groups(index_dict, response_type)
    mutual = len([i for i in consummatory_actions if i in prediction_responses])
    only_consummatory = len([1 for i in consummatory_actions if i not in prediction_responses])
    only_expectation = len([1 for i in prediction_responses if i not in consummatory_actions])
    return [only_consummatory, only_expectation, mutual]


def barplot_all_mice(water, food):
    """Plot every mouse's major group sizes, their mean and SEM, one panel per day."""
    labels = ['Consummatory actions', 'Prediction responses']

    plt.figure(figsize=[21, 12])
    plt.suptitle('Mice summary major groups', fontsize=30)

    plt.subplot(1, 2, 1)
    plt.title('Water responses', fontsize=25)
    for mouse in water:
        plt.plot(labels, mouse, c='lightgrey')
    mean_values = [np.mean([m[c] for m in water]) for c in range(len(labels))]
    sem_values = [np.std([m[c] for m in water]) / np.sqrt(len(water)) for c in range(len(labels))]
    plt.bar(labels, mean_values, yerr=sem_values, capsize=8,
            error_kw={'elinewidth': 2, 'capthick': 2}, color='darkblue')
    plt.xlabel('Cell types')
    plt.ylabel('% cells')
    plt.ylim(-10, 110)
    plt.xticks(fontsize=15)

    plt.subplot(1, 2, 2)
    plt.title('Food responses', fontsize=25)
    for mouse in food:
        plt.plot(labels, mouse, c='lightgrey')
    mean_values = [np.mean([m[c] for m in food]) for c in range(len(labels))]
    sem_values = [np.std([m[c] for m in food]) / np.sqrt(len(food)) for c in range(len(labels))]
    plt.bar(labels, mean_values, yerr=sem_values, capsize=8,
            error_kw={'elinewidth': 2, 'capthick': 2}, color='darkred')
    plt.xlabel('Cell types')
    plt.ylabel('% cells')
    plt.ylim(-10, 110)
    plt.xticks(fontsize=15)

    plt.savefig(join(PATH, 'summary_major_groups.svg'))
    plt.savefig(join(PATH, 'summary_major_groups.jpg'))
    plt.close()


def visualize_venn_diagrams(water, food):
    """Venn diagram of the two major groups, the cells of all mice pooled, one panel per day."""
    titles = ['water', 'food']

    plt.figure(figsize=(21, 21))
    plt.suptitle('Venn major groups all mice', fontsize=30)

    for i, mice in enumerate([water, food]):
        plt.subplot(2, 1, i + 1)
        plt.title(titles[i], fontsize=20)
        n_cells_conditions = [sum([mouse[part] for mouse in mice]) for part in range(3)]
        n_cells = sum(n_cells_conditions)
        percentile = [round(d / n_cells * 100) for d in n_cells_conditions]
        venn = venn2(subsets=percentile, set_labels=('Consummatory', 'Expectation'), alpha=1)
        for text in venn.set_labels:
            text.set_fontsize(14)
        for text in venn.subset_labels:
            if text:
                text.set_fontsize(16)
        venn.get_patch_by_id('10').set_color('blue')
        venn.get_patch_by_id('01').set_color('red')

    plt.savefig(join(VENN_PATH, 'venn_summary_major_groups.svg'))
    plt.savefig(join(VENN_PATH, 'venn_summary_major_groups.jpg'))
    plt.close()


def print_responsive_mean_std(index_dicts):
    """Print mean ± std (across mice) of the number of responsive cells per mouse, for each reward."""
    for response_type in ['water', 'food']:
        n_responsive = [d['n_cells'] - len(d[f'{response_type}_nothing']) - len(d[f'{response_type}_expected_rewards'])
                        for d in index_dicts]
        print(f'{response_type}: {np.mean(n_responsive):.0f} ± {np.std(n_responsive):.0f} '
              f'responsive cells per mouse (n = {len(index_dicts)} mice)')


def main():
    """Collect the major groups of every mouse and plot the bar plot and the Venn diagram."""
    index_dicts = []
    names = []
    for mouse_dict in CELL_TYPES_MICE:
        mouse = Mouse(mouse_dict, mouse_dict[DAYS], mouse_dict[WEEK])
        index_dicts.append(
            np.load(join(mouse.week.data_dir_path, 'cell_types_classification.npy'), allow_pickle=True)[()])
        names.append(mouse.name)
        print(f'finished {mouse.name}')

    print_responsive_mean_std(index_dicts)
    barplot_all_mice([major_group_percentages(d, 'water') for d in index_dicts],
                     [major_group_percentages(d, 'food') for d in index_dicts])
    visualize_venn_diagrams([overlap_counts(d, 'water') for d in index_dicts],
                            [overlap_counts(d, 'food') for d in index_dicts])


if __name__ == '__main__':
    main()
