"""Share of omission and surprise prediction errors in each prediction error group.

For every prediction error group, on the thirsty and on the hungry day, the
percentage of the group's cells whose prediction error is in the omission
trials and in the surprise trials, as marked by classify_into_responses_types.py.
A cell can count in both. Mean and SEM across the mice of the cell types
experiment, each mouse drawn as a line. Descriptive only, no test. Reads
cell_types_classification.npy from the classification. Part of
responses_types/groups_summary.
"""
import numpy as np
from os.path import join
import matplotlib.pyplot as plt

from core.config import *
from core.mouse import Mouse

plt.rcParams['svg.fonttype'] = 'none'

DAYS = 'cell_types_days'
WEEK = 'cell_types_week'

GROUPS = ['general', 'enhanced', 'suppressed', 'specific', 'signed']
PATH = join(RESULTS_PATH, 'responses_types', 'percent_omission_surprise_in_pe')


def groups_classification(cells_classification, reward):
    """Percentage of each group's cells with an omission and a surprise prediction error, on one day.

    A group with no cells gives NaN.
    """
    pe_response = cells_classification[f'{reward}_pe']
    percentages = []
    for group in GROUPS:
        relevant_cells = cells_classification[f'{reward}_{group}_prediction_errors']
        if len(relevant_cells) == 0:
            percentages.append([np.nan, np.nan])
            continue
        omission_response = [pe_response[cell] for cell in relevant_cells if pe_response[cell][0] == 1]
        surprise_response = [pe_response[cell] for cell in relevant_cells if pe_response[cell][1] == 1]
        percent_omission = len(omission_response) / len(relevant_cells) * 100
        percent_surprise = len(surprise_response) / len(relevant_cells) * 100
        percentages.append([percent_omission, percent_surprise])

    return percentages


def sem(values):
    """SEM across mice, ignoring NaN, and 0 when fewer than two values are left."""
    values = [v for v in values if not np.isnan(v)]
    if len(values) < 2:
        return 0
    return np.nanstd(values) / np.sqrt(len(values))


def summary_mice(mice_data):
    """Plot the mean, SEM and single mouse percentages, one panel per day."""
    water = [m[0] for m in mice_data]
    food = [m[1] for m in mice_data]
    titles = ['water', 'food']
    bar_width = 0.35
    indices = np.arange(len(GROUPS))

    plt.figure(figsize=(20, 15))
    for i, classification in enumerate([water, food]):
        mean_omission = [np.nanmean([m[g][0] for m in classification]) for g in range(len(GROUPS))]
        mean_surprise = [np.nanmean([m[g][1] for m in classification]) for g in range(len(GROUPS))]

        sem_omission = [sem([m[g][0] for m in classification]) for g in range(len(GROUPS))]
        sem_surprise = [sem([m[g][1] for m in classification]) for g in range(len(GROUPS))]

        plt.subplot(2, 1, i + 1)
        plt.title(f'{titles[i]} responses')
        plt.bar(indices - bar_width / 2, mean_omission, yerr=sem_omission, width=bar_width, color='blue',
                label='Omission', capsize=6, error_kw={'elinewidth': 2, 'capthick': 2})
        plt.bar(indices + bar_width / 2, mean_surprise, yerr=sem_surprise, width=bar_width, color='red',
                label='Surprise', capsize=6, error_kw={'elinewidth': 2, 'capthick': 2})

        for group in range(len(GROUPS)):
            location = [indices[group] - bar_width / 2, indices[group] + bar_width / 2]
            for mouse in range(len(mice_data)):
                plt.plot([location[0], location[1]], classification[mouse][group], color='gray', alpha=0.5)

        plt.ylabel('Percent')
        plt.xticks(indices, GROUPS, fontsize=20)
        plt.yticks([0, 50, 100])
        plt.legend()

    plt.savefig(join(PATH, 'summary_percent_omission_surprise_in_pe.jpg'))
    plt.savefig(join(PATH, 'summary_percent_omission_surprise_in_pe.svg'))
    plt.close()


def main():
    """Collect the percentages of every mouse and plot them."""
    mice_data = []
    for mouse_dict in CELL_TYPES_MICE:
        mouse = Mouse(mouse_dict, mouse_dict[DAYS], mouse_dict[WEEK])
        classification_dict = np.load(
            join(mouse.week.data_dir_path, 'cell_types_classification.npy'), allow_pickle=True)[()]
        mice_data.append([groups_classification(classification_dict, 'water'),
                          groups_classification(classification_dict, 'food')])
        print(f'finished {mouse.name}')
    summary_mice(mice_data)


if __name__ == '__main__':
    main()
