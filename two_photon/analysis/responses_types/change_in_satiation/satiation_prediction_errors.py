"""Change of the water omission and surprise responses along the session, as the mouse becomes sated.

Run once for the omission and once for the surprise trials, on the thirsty day.
For every cell in the licks group, in the second main group (predictions for
omissions, consumption for surprises) and among the prediction error cells not
in that second group, the mean response over the first N_EDGE_TRIALS trials of
that type (start) and over the last N_EDGE_TRIALS (end), in the cell's best
phase. The cells of all mice of the cell types experiment are pooled; a mouse's
cells of a group are left out when it has fewer than MIN_CELLS in it. The summary
is the same as in satiation_main_groups.py. Reads cell_types_classification.npy
and dict_mean_responses_per_trial.npy from the classification. Part of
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

# Trial type: its position in 'water_indexes', the second group and its short name, and the output folder
TRIAL_TYPES = {
    'omissions': [0, 'predictions', 'P', join('omissions', 'all_omission')],
    'surprises': [1, 'consumption', 'C', 'surprises'],
}
PE_GROUPS = ['general', 'enhanced', 'suppressed', 'specific', 'signed']
N_EDGE_TRIALS = 5
MIN_TRIALS = 6
PATH = join(RESULTS_PATH, 'responses_types', 'satiation')


def start_end_responses(mouse, responses_dict, cells, trial_type):
    """Mean response of each cell over the first and over the last water trials of one type.

    Groups with fewer than MIN_CELLS cells, and days with fewer than
    MIN_TRIALS trials of the type, give empty lists.
    """
    if len(cells) < MIN_CELLS:
        return [[], []]

    responses = responses_dict[f'water_{trial_type}']
    index = responses_dict['water_indexes'][TRIAL_TYPES[trial_type][0]]
    if trial_type == 'surprises' and mouse.name == 'YP79':
        # YP79: surprise trials after its third to last drank trial are left out
        reward_index = np.load(join(mouse.week.data_dir_path, 'licks_onsets.npy'), allow_pickle=True)[()]['drank_index']
        index = [i for i in index if i < reward_index[-3]]
        responses = [cell_responses[:len(index)] for cell_responses in responses]

    if len(index) < MIN_TRIALS:
        return [[], []]

    start_responses = [np.mean(responses[cell][:N_EDGE_TRIALS]) for cell in cells]
    end_responses = [np.mean(responses[cell][-N_EDGE_TRIALS:]) for cell in cells]
    return [start_responses, end_responses]


def mouse_groups(mouse, trial_type):
    """Start and end responses of the three groups of one mouse, on the thirsty day."""
    week_data = mouse.week.data_dir_path
    cell_groups = np.load(join(week_data, 'cell_types_classification.npy'), allow_pickle=True)[()]
    dict_responses = np.load(join(week_data, 'dict_mean_responses_per_trial.npy'), allow_pickle=True)[()]
    second_group = TRIAL_TYPES[trial_type][1]

    all_pe = list(set(np.hstack([cell_groups[f'water_{g}_prediction_errors'] for g in PE_GROUPS]).astype(int)))
    only_pe = [i for i in all_pe if i not in cell_groups[f'water_{second_group}']]
    groups = [cell_groups['water_licks'], cell_groups[f'water_{second_group}'], only_pe]
    return [start_end_responses(mouse, dict_responses, cells, trial_type) for cells in groups]


def main():
    """For omissions and then surprises, pool the start and end responses of all mice and plot the summary."""
    mice = [Mouse(mouse_dict, mouse_dict[DAYS], mouse_dict[WEEK]) for mouse_dict in CELL_TYPES_MICE]
    for trial_type, (_, second_group, short_name, folder) in TRIAL_TYPES.items():
        all_w = []
        for mouse in mice:
            all_w.append(mouse_groups(mouse, trial_type))
            print(f'finished {mouse.name} {trial_type}')

        group_names = ['licks', second_group, 'prediction_errors']
        water_groups = [[np.hstack([m[c][i] for m in all_w]) for i in range(2)] for c in range(len(group_names))]
        plot_summary(water_groups, None, group_names, ['L', short_name, 'PE'], join(PATH, folder),
                     f'{trial_type}_pooled_summary_satiation_by_groups')


if __name__ == '__main__':
    main()
