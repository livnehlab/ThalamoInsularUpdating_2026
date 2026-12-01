"""Heatmaps of the response type groups, one row per cell.

For every mouse of the cell types experiment, each cell's rewarded, omission
and surprise responses in its best phase are laid side by side, and the cells
are grouped by response type and sorted within each group by their rewarded
response. Two figures per mouse: the main groups (consummatory actions,
consumption, predictions) and the prediction error groups. Reads
cell_types_classification.npy and cell_types_activity_2_sec_bl.npy from the
classification. Part of responses_types/heatmaps.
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

# Figure name: output folder, group keys and their labels
GROUP_SETS = {
    'main': ['main_responses', ['licks', 'consumption', 'predictions'],
             ['Consummatory actions', 'Consumption', 'Predictions']],
    'prediction_error': ['prediction_error_responses',
                         ['general_prediction_errors', 'enhanced_prediction_errors',
                          'suppressed_prediction_errors', 'specific_prediction_errors',
                          'signed_prediction_errors'],
                         ['general PE', 'enhanced PE', 'suppressed PE', 'specific PE', 'signed PE']],
}
PATH = join(RESULTS_PATH, 'cell_types', 'heatmaps')

# Display window, in seconds from the start of the long responses (which start
# 3 s before the onset): from 2 s before the onset (the cue onset itself for the
# food cue phase) to 5 s after it on the thirsty day and 7 s after it on the
# hungry day.
DISPLAY_START_SEC = 1
WATER_END_SEC = 8
FOOD_END_SEC = 10


class ResponseTypesHeatmap(Visualizer):
    """Plots the response type heatmaps of one mouse."""

    def __init__(self, mouse):
        super().__init__(mouse.sec_hz)
        self.mouse = mouse
        self.week_data = mouse.week.data_dir_path

    def plot_configurations(self, title, activity, groups_size, n_cells, labels, segment_length):
        """Heatmap of one day, the groups separated by lines and labelled with their share of cells."""
        percentage_groups = [round(g / n_cells * 100, 2) for g in groups_size]
        labels = [f'{percentage_groups[i]}%\n{group_name}' for i, group_name in enumerate(labels)]

        segments_centers = [segment_length * (i + 0.5) for i in range(3)]
        section_boundaries = np.cumsum(groups_size)
        min_value = np.percentile(activity.to_numpy(), 5)
        max_value = np.percentile(activity.to_numpy(), 90)
        color = sns.diverging_palette(255, 10, sep=50, n=100, as_cmap=True)

        plt.title(title, fontsize=25)
        img = plt.imshow(activity, cmap=color, norm=TwoSlopeNorm(vmin=min_value, vcenter=0, vmax=max_value),
                         aspect='auto', interpolation='nearest', rasterized=True)
        plt.colorbar(img)
        plt.xticks(segments_centers, ['Reward', 'Omission', 'Surprise'], rotation=0, fontsize=20)

        for boundary in section_boundaries[:-1]:
            plt.axhline(y=boundary, linewidth=1, color='black', linestyle='--')
        y_ticks = [(section_boundaries[i] - groups_size[i] / 2) for i in range(len(labels))]
        plt.yticks(y_ticks, labels, fontsize=20)

    def groups_activity(self, cells_classification, responses, reward, groups):
        """Stack the cells of the given groups, each group sorted by the mean rewarded response.

        Returns the activity, the size of each group and the length of each
        trial type's segment.
        """
        start = self.sec_hz * DISPLAY_START_SEC
        if reward == 'water':
            phases_names = ['first_water', 'reward_water', 'last_water']
            end = self.sec_hz * WATER_END_SEC
        else:
            phases_names = ['food_lick', 'food_cue', 'food_reward']
            end = self.sec_hz * FOOD_END_SEC

        cells_groups = [cells_classification[f'{reward}_{group}'] for group in groups]
        phases = cells_classification[f'phases_{reward}']
        groups_size = [len(g) for g in cells_groups]

        group_responses = []
        for group in cells_groups:
            cells_activity = [
                np.hstack([responses[phases_names[phases[cell]]][trial][cell][0][start:end] for trial in range(3)])
                for cell in group]
            relevant_reward = [c[:end - start] for c in cells_activity]
            sorted_indexes = [idx for idx, _ in sorted(enumerate(relevant_reward), key=lambda x: np.mean(x[1]))]
            group_activity_reordered = [cells_activity[i] for i in sorted_indexes]
            group_responses.extend(group_activity_reordered)
        return pd.DataFrame(group_responses), groups_size, end - start

    def run(self):
        """Save the main and the prediction error heatmaps of the mouse."""
        classification_dict = np.load(join(self.week_data, 'cell_types_classification.npy'), allow_pickle=True)[()]
        responses = np.load(join(self.week_data, 'cell_types_activity_2_sec_bl.npy'), allow_pickle=True)[()]
        n_cells_water = classification_dict['n_cells'] - len(classification_dict['water_nothing'])
        n_cells_food = classification_dict['n_cells'] - len(classification_dict['food_nothing'])

        for name, (folder, groups, labels) in GROUP_SETS.items():
            activity_water, groups_size_water, length_water = self.groups_activity(
                classification_dict, responses, 'water', groups)
            activity_food, groups_size_food, length_food = self.groups_activity(
                classification_dict, responses, 'food', groups)

            plt.figure(figsize=(30, 18))
            plt.suptitle(f'{self.mouse.name} {name} groups cell types', fontsize=30)

            plt.subplot(1, 2, 1)
            self.plot_configurations('water', activity_water, groups_size_water, n_cells_water, labels, length_water)

            plt.subplot(1, 2, 2)
            self.plot_configurations('food', activity_food, groups_size_food, n_cells_food, labels, length_food)

            plt.subplots_adjust(wspace=0.5)
            plt.savefig(join(PATH, folder, f'{self.mouse.name}_{name}_groups_cell_types.svg'))
            plt.close()


def main():
    """Plot the heatmaps of every mouse of the cell types experiment."""
    for mouse_dict in CELL_TYPES_MICE:
        mouse = Mouse(mouse_dict, mouse_dict[DAYS], mouse_dict[WEEK])
        ResponseTypesHeatmap(mouse).run()
        print(f'finished {mouse.name}')


if __name__ == '__main__':
    main()
