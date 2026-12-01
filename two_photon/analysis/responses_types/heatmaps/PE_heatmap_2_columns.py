"""Heatmaps of the prediction error groups, rewarded and prediction error response side by side.

For every mouse of the cell types experiment, each prediction error cell is one
row: its rewarded response in its best phase, then its response in the trial
type that carries its prediction error (omission when relevant, otherwise
surprise), as marked by classify_into_responses_types.py. Cells are grouped by
prediction error type and sorted within each group by their rewarded response.
Reads cell_types_classification.npy and cell_types_activity_2_sec_bl.npy from
the classification. Part of responses_types/heatmaps.
"""
import numpy as np
import pandas as pd
import seaborn as sns
from os.path import join
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

from core.config import *
from core.mouse import Mouse
from core.visualizer import Visualizer

plt.rcParams['svg.fonttype'] = 'none'

DAYS = 'cell_types_days'
WEEK = 'cell_types_week'

PATH = join(RESULTS_PATH, 'cell_types', 'heatmaps', 'prediction_error_responses', 'two_columns')

# Display window, in seconds from the start of the long responses (which start
# 3 s before the onset): to 5 s after the onset on the thirsty day and 7 s after
# it on the hungry day.
WATER_END_SEC = 8
FOOD_END_SEC = 10


class PredictionErrorHeatmap(Visualizer):
    """Plots the two column prediction error heatmap of one mouse."""

    def __init__(self, mouse):
        super().__init__(mouse.sec_hz)
        self.mouse = mouse
        self.week_data = mouse.week.data_dir_path

    def plot_configurations(self, title, activity, groups_size, n_cells, segment_length):
        """Heatmap of one day, the groups separated by lines and labelled with their share of cells."""
        labels = ['general PE', 'enhanced PE', 'suppressed PE', 'specific PE', 'signed PE']

        percentage_groups = [round(g / n_cells * 100, 2) for g in groups_size]
        labels = [f'{percentage_groups[i]}%\n{group_name}' for i, group_name in enumerate(labels)]

        segments_centers = [segment_length * (i + 0.5) for i in range(2)]
        section_boundaries = np.cumsum(groups_size)
        min_value = np.percentile(activity.to_numpy(), 10)
        max_value = np.percentile(activity.to_numpy(), 95)
        color = sns.diverging_palette(255, 10, sep=40, n=100, as_cmap=True)

        plt.title(title, fontsize=25)
        img = plt.imshow(activity, cmap=color, norm=TwoSlopeNorm(vmin=min_value, vcenter=0, vmax=max_value),
                         aspect='auto', interpolation='nearest', rasterized=True)
        plt.colorbar(img)
        plt.xticks(segments_centers, ['Reward', 'PE'], rotation=0, fontsize=20)

        for boundary in section_boundaries[:-1]:
            plt.axhline(y=boundary, linewidth=1, color='black', linestyle='--')
        y_ticks = [(section_boundaries[i] - groups_size[i] / 2) for i in range(len(labels))]
        plt.yticks(y_ticks, labels, fontsize=20)

    def groups_activity(self, cells_classification, responses, reward):
        """Stack the prediction error groups, each sorted by the mean rewarded response.

        Returns the activity, the size of each group and the length of each
        column.
        """
        if reward == 'water':
            phases_names = ['first_water', 'reward_water', 'last_water']
            end = self.sec_hz * WATER_END_SEC
        else:
            phases_names = ['food_lick', 'food_cue', 'food_reward']
            end = self.sec_hz * FOOD_END_SEC

        cells_groups = [cells_classification[f'{reward}_{response_type}_prediction_errors']
                        for response_type in ['general', 'enhanced', 'suppressed', 'specific', 'signed']]
        relevant_response = cells_classification[f'{reward}_pe']

        phases = cells_classification[f'phases_{reward}']
        groups_size = [len(g) for g in cells_groups]

        group_responses = []
        for group in cells_groups:
            cells_activity = []
            for cell in group:
                reward_response = responses[phases_names[phases[cell]]][0][cell][0][:end]
                if relevant_response[cell][0] == 1:
                    pe_response = responses[phases_names[phases[cell]]][1][cell][0][:end]
                else:
                    pe_response = responses[phases_names[phases[cell]]][2][cell][0][:end]
                cells_activity.append(np.concatenate((reward_response, pe_response), axis=0))

            relevant_reward = [c[:end] for c in cells_activity]
            sorted_indexes = [idx for idx, _ in sorted(enumerate(relevant_reward), key=lambda x: np.mean(x[1]))]
            group_activity_reordered = [cells_activity[i] for i in sorted_indexes]
            group_responses.extend(group_activity_reordered)
        return pd.DataFrame(group_responses), groups_size, end

    def run(self):
        """Save the prediction error heatmap of the mouse, one panel per day."""
        classification_dict = np.load(join(self.week_data, 'cell_types_classification.npy'), allow_pickle=True)[()]
        responses = np.load(join(self.week_data, 'cell_types_activity_2_sec_bl.npy'), allow_pickle=True)[()]
        activity_water, groups_size_water, length_water = self.groups_activity(classification_dict, responses, 'water')
        activity_food, groups_size_food, length_food = self.groups_activity(classification_dict, responses, 'food')
        n_cells_water = classification_dict['n_cells'] - len(classification_dict['water_nothing'])
        n_cells_food = classification_dict['n_cells'] - len(classification_dict['food_nothing'])

        plt.figure(figsize=(30, 18))
        plt.suptitle(f'{self.mouse.name} PE groups cell types', fontsize=30)

        plt.subplot(1, 2, 1)
        self.plot_configurations('water', activity_water, groups_size_water, n_cells_water, length_water)

        plt.subplot(1, 2, 2)
        self.plot_configurations('food', activity_food, groups_size_food, n_cells_food, length_food)

        plt.subplots_adjust(wspace=0.5)
        plt.savefig(join(PATH, f'{self.mouse.name}_PE_groups_cell_types.jpg'))
        plt.close()


def main():
    """Plot the heatmap of every mouse of the cell types experiment."""
    for mouse_dict in CELL_TYPES_MICE:
        mouse = Mouse(mouse_dict, mouse_dict[DAYS], mouse_dict[WEEK])
        PredictionErrorHeatmap(mouse).run()
        print(f'finished {mouse.name}')


if __name__ == '__main__':
    main()
