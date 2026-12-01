"""Change of the main groups' rewarded responses along the session, as the mouse becomes sated.

For every cell in the licks, consumption and predictions groups, the mean
response over the first N_EDGE_TRIALS rewarded trials of the session (start)
and over the last N_EDGE_TRIALS (end), in the cell's best phase. The cells of
all mice of the cell types experiment are pooled; a mouse's cells of a group
are left out when it has fewer than MIN_CELLS in it. The summary shows each
group's start-end correlation and slope with their standard errors, and the
groups compared two by two. Reads cell_types_classification.npy and
dict_mean_responses_per_trial.npy from the classification. Part of
responses_types/change_in_satiation.
"""
import numpy as np
from os.path import join
import matplotlib.pyplot as plt

from core.config import *
from core.mouse import Mouse
from analysis.responses_types.change_in_satiation.cell_types_satiation_analyzer import MIN_CELLS, plot_summary

plt.rcParams['svg.fonttype'] = 'none'

DAYS = 'cell_types_days'
WEEK = 'cell_types_week'

MAIN_GROUPS = ['licks', 'consumption', 'predictions']
N_EDGE_TRIALS = 30
PATH = join(RESULTS_PATH, 'responses_types', 'satiation', 'main_groups_phases')


def start_end_responses(responses, cells):
    """Mean response of each cell over the first and over the last trials of the session.

    Uses N_EDGE_TRIALS trials, or half of the trials when there are fewer than
    twice that. Groups with fewer than MIN_CELLS cells give empty lists.
    """
    if len(cells) < MIN_CELLS:
        return [[], []]

    window = min(N_EDGE_TRIALS, int(len(responses[cells[0]]) / 2))
    x_responses = [np.mean(responses[cell][:window]) for cell in cells]
    y_responses = [np.mean(responses[cell][-window:]) for cell in cells]

    return [x_responses, y_responses]


def print_group_counts(water_groups, food_groups):
    """Print the number of pooled cells in each group, for water and for food."""
    for reward, groups in [('water', water_groups), ('food', food_groups)]:
        for group_name, (start, end) in zip(MAIN_GROUPS, groups):
            print(f'{reward} {group_name}: {len(start)} cells')


def main():
    """Collect the start and end responses of every mouse, pool them and plot the summary."""
    all_w, all_f = [], []
    for mouse_dict in CELL_TYPES_MICE:
        mouse = Mouse(mouse_dict, mouse_dict[DAYS], mouse_dict[WEEK])
        week_data = mouse.week.data_dir_path
        cell_groups = np.load(join(week_data, 'cell_types_classification.npy'), allow_pickle=True)[()]
        dict_responses = np.load(join(week_data, 'dict_mean_responses_per_trial.npy'), allow_pickle=True)[()]
        all_w.append([start_end_responses(dict_responses['water_rewards'], cell_groups[f'water_{g}'])
                      for g in MAIN_GROUPS])
        all_f.append([start_end_responses(dict_responses['food_rewards'], cell_groups[f'food_{g}'])
                      for g in MAIN_GROUPS])
        print(f'finished {mouse.name}')

    water_groups = [[np.hstack([m[c][i] for m in all_w]) for i in range(2)] for c in range(len(MAIN_GROUPS))]
    food_groups = [[np.hstack([m[c][i] for m in all_f]) for i in range(2)] for c in range(len(MAIN_GROUPS))]
    print_group_counts(water_groups, food_groups)
    plot_summary(water_groups, food_groups, MAIN_GROUPS, ['L', 'C', 'P'], PATH, 'pooled_summary_satiation_by_groups')


if __name__ == '__main__':
    main()
