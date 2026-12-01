"""Bar plot of the response type group sizes across all mice.

For every mouse of the cell types experiment, the percentage of its cells in
each response type group on the thirsty and on the hungry day, taken from
cell_types_classification.npy (written by classify_into_responses_types.py).
Each mouse is a dot and the bar is the mean across mice. Part of
responses_types/classification.
"""
import numpy as np
from os.path import join
import matplotlib.pyplot as plt

from core.config import *
from core.mouse import Mouse

DAYS = 'cell_types_days'
WEEK = 'cell_types_week'

GROUPS = ['licks', 'consumption', 'predictions', 'general_prediction_errors', 'enhanced_prediction_errors',
          'suppressed_prediction_errors', 'specific_prediction_errors', 'signed_prediction_errors',
          'expected_rewards', 'nothing']


def group_percentages(mouse):
    """Percentage of the mouse's cells in each group, on the thirsty and the hungry day."""
    index_dict = np.load(join(mouse.week.data_dir_path, 'cell_types_classification.npy'), allow_pickle=True)[()]
    water = [len(index_dict[f'water_{group}']) / index_dict['n_cells'] * 100 for group in GROUPS]
    food = [len(index_dict[f'food_{group}']) / index_dict['n_cells'] * 100 for group in GROUPS]
    return water, food


def barplot_all_mice(water, food):
    """Plot every mouse's group sizes and their mean, one panel per day."""
    labels = [
        'Consummatory\n actions', 'Consumption', 'Predictions', 'General\nPE', 'Enhanced\nPE', 'Suppressed\nPE',
        'Specific\nPE', 'Signed\nPE', 'Expected\nreward', 'No\nresponse']
    plt.figure(figsize=[30, 12])

    plt.subplot(2, 1, 1)
    for mouse in water:
        plt.scatter(labels, mouse, c='black', alpha=0.7)
        plt.plot(labels, mouse, c='lightgrey', alpha=0.5)
    mean_values = [np.mean([m[c] for m in water]) for c in range(len(labels))]
    plt.bar(labels, mean_values, color='darkblue', alpha=0.4)
    plt.xlabel('Cell types')
    plt.ylabel('% cells')
    plt.ylim(-10, 80)
    plt.title('Water responses')

    plt.subplot(2, 1, 2)
    for mouse in food:
        plt.scatter(labels, mouse, c='black', alpha=0.7)
        plt.plot(labels, mouse, c='lightgrey', alpha=0.5)
    mean_values = [np.mean([m[c] for m in food]) for c in range(len(labels))]
    plt.bar(labels, mean_values, color='darkred', alpha=0.4)
    plt.xlabel('Cell types')
    plt.ylabel('% cells')
    plt.ylim(-10, 80)
    plt.title('Food responses')

    plt.savefig(join(RESULTS_PATH, 'cell_types', 'classification', 'barplot_all_cells_types.jpg'))
    plt.close()


def main():
    """Collect the group sizes of every mouse and plot them."""
    all_mice_water = []
    all_mice_food = []
    for mouse_dict in CELL_TYPES_MICE:
        mouse = Mouse(mouse_dict, mouse_dict[DAYS], mouse_dict[WEEK])
        water, food = group_percentages(mouse)
        all_mice_water.append(water)
        all_mice_food.append(food)
        print(f'finished {mouse.name}')
    barplot_all_mice(all_mice_water, all_mice_food)


if __name__ == '__main__':
    main()
