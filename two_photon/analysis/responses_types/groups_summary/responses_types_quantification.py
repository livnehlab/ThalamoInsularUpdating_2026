"""Bar plots of the response type group sizes across all mice.

Two figures, each with the thirsty and the hungry day. The main figure shows
the consummatory action (licks), consumption, prediction and prediction error
cells as a percentage of the responsive cells (all cells but those with no
response or an expected reward response); a cell can be in more than one. The
prediction error figure shows the five prediction error groups as a
percentage of all prediction error cells. Each mouse is a line, the bar is the
mean with its SEM. Reads cell_types_classification.npy from the
classification. Part of responses_types/groups_summary.
"""
import numpy as np
from os.path import join
import matplotlib.pyplot as plt

from core.config import *
from core.mouse import Mouse

plt.rcParams['svg.fonttype'] = 'none'

DAYS = 'cell_types_days'
WEEK = 'cell_types_week'

PE_GROUPS = ['general', 'enhanced', 'suppressed', 'specific', 'signed']
PATH = join(RESULTS_PATH, 'responses_types', 'summary_barplots')


def percentages_pe(index_dict, response_type):
    """Share of each prediction error group among all prediction error cells, on one day."""
    relevant_indexes = [index_dict[f'{response_type}_{cell_type}_prediction_errors'] for cell_type in PE_GROUPS]
    n_cells = len(set([item for sublist in relevant_indexes for item in sublist]))
    return [len(i) / n_cells * 100 for i in relevant_indexes]


def percentages_main(index_dict, response_type):
    """Share of the main groups and of all prediction error cells among the responsive cells, on one day."""
    n_cells = index_dict['n_cells'] - len(index_dict[f'{response_type}_nothing']) - len(
        index_dict[f'{response_type}_expected_rewards'])
    relevant_indexes = [
        index_dict[f'{response_type}_{cell_type}'] for cell_type in ['licks', 'consumption', 'predictions']]
    prediction_errors = list(set(np.hstack([
        index_dict[f'{response_type}_{cell_type}_prediction_errors'] for cell_type in PE_GROUPS]).astype(int)))
    relevant_indexes.append(prediction_errors)
    return [len(i) / n_cells * 100 for i in relevant_indexes]


def barplot_all_mice(water, food, labels, main_title, name):
    """Plot every mouse's group sizes, their mean and SEM, one panel per day."""
    plt.figure(figsize=[21, 12])
    plt.suptitle(main_title, fontsize=30)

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

    plt.savefig(join(PATH, f'barplot_predictions_types_{name}.svg'))
    plt.savefig(join(PATH, f'barplot_predictions_types_{name}.jpg'))
    plt.close()


def main():
    """Load the classification of every mouse and plot both figures."""
    index_dicts = []
    for mouse_dict in CELL_TYPES_MICE:
        mouse = Mouse(mouse_dict, mouse_dict[DAYS], mouse_dict[WEEK])
        index_dicts.append(
            np.load(join(mouse.week.data_dir_path, 'cell_types_classification.npy'), allow_pickle=True)[()])
        print(f'finished {mouse.name}')

    for name, percentages, labels, main_title in [
        ['main', percentages_main, ['Consummatory\n actions', 'Consumption', 'Predictions', 'Prediction\n error'],
         'Summary groups main responses'],
        ['pe', percentages_pe, PE_GROUPS, 'Summary groups prediction error responses'],
    ]:
        water = [percentages(index_dict, 'water') for index_dict in index_dicts]
        food = [percentages(index_dict, 'food') for index_dict in index_dicts]
        barplot_all_mice(water, food, labels, main_title, name)


if __name__ == '__main__':
    main()
