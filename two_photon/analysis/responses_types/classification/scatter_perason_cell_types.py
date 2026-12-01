"""Scatter of the reward-omission against the reward-surprise Pearson correlation, per group.

For every mouse of the cell types experiment and every cell in the licks,
predictions and consumption groups, the Pearson correlations of its best
phase, one panel per group and one figure per day. The colour shows which
amplitudes were significant too: red both, blue reward-omission only, green
reward-surprise only, black neither. Reads cell_types_classification.npy and
pearson_classification_final.npy. Part of responses_types/classification.
"""
import numpy as np
from os.path import join
import matplotlib.pyplot as plt

from core.config import *
from core.mouse import Mouse
from core.visualizer import Visualizer

plt.rcParams['svg.fonttype'] = 'none'

DAYS = 'cell_types_days'
WEEK = 'cell_types_week'

PATH = join(RESULTS_PATH, 'cell_types', 'classification', 'scatter_pearson_cell_types')


class PearsonScatter(Visualizer):
    """Plots the Pearson scatters of one mouse."""

    def __init__(self, mouse):
        super().__init__(mouse.sec_hz)
        self.mouse = mouse
        self.week_data = mouse.week.data_dir_path

    def find_pearsons_score(self, cell_types_dict, pearson_score, reward_type):
        """Pearson correlations and colours of the cells of each group, in their best phase, on one day."""
        if reward_type == 'water':
            phases = ['first_water', 'reward_water', 'last_water']
        else:
            phases = ['food_lick', 'food_cue', 'food_reward']

        groups = [cell_types_dict[f'{reward_type}_{g}'] for g in ['licks', 'predictions', 'consumption']]
        best_phase = cell_types_dict[f'phases_{reward_type}']

        reward_omission = []
        r_o_colors = []
        reward_surprise = []
        r_s_colors = []
        for cell in range(cell_types_dict['n_cells']):
            phase = phases[best_phase[cell]]
            pearsons = pearson_score[phase]['pearson'][cell]
            sig_amplitude = pearson_score[phase]['sig_amplitude'][cell]
            reward_omission.append(pearsons[0])
            reward_surprise.append(pearsons[1])
            r_o_colors.append(sig_amplitude[0])
            r_s_colors.append(sig_amplitude[1])

        groups_values = []
        colors = []
        for group in groups:
            r_o = [reward_omission[cell] for cell in group]
            r_s = [reward_surprise[cell] for cell in group]
            groups_values.append([r_o, r_s])
            group_colors = []
            for cell in group:
                if r_o_colors[cell] and r_s_colors[cell]:
                    group_colors.append('red')
                elif r_o_colors[cell]:
                    group_colors.append('blue')
                elif r_s_colors[cell]:
                    group_colors.append('green')
                else:
                    group_colors.append('black')
            colors.append(group_colors)

        return groups_values, colors

    def visualize(self, groups, groups_colors, reward):
        """One scatter per group for one day."""
        groups_names = ['Licks', 'Predictions', 'Consumption']
        plt.figure(figsize=(30, 18))
        plt.suptitle(f'Groups pearson scatter - {reward}', size=25)

        for i in range(len(groups)):
            plt.subplot(1, 3, i + 1)
            self.plot_scatter(groups[i], ['r-o', 'r-s'], groups_names[i], colors=groups_colors[i])

        plt.savefig(join(PATH, f'{self.mouse.name}_{reward}_pearson_scatter.jpg'))
        plt.close()

    def run(self):
        """Plot the scatters of the thirsty and the hungry day."""
        cell_types_dict = np.load(join(self.week_data, 'cell_types_classification.npy'), allow_pickle=True)[()]
        pearson_score = np.load(join(self.week_data, 'pearson_classification_final.npy'), allow_pickle=True)[()]
        water_groups, water_colors = self.find_pearsons_score(cell_types_dict, pearson_score, 'water')
        self.visualize(water_groups, water_colors, 'water')
        food_groups, food_colors = self.find_pearsons_score(cell_types_dict, pearson_score, 'food')
        self.visualize(food_groups, food_colors, 'food')


def main():
    """Plot the scatters of every mouse of the cell types experiment."""
    for mouse_dict in CELL_TYPES_MICE:
        mouse = Mouse(mouse_dict, mouse_dict[DAYS], mouse_dict[WEEK])
        PearsonScatter(mouse).run()
        print(f'finished {mouse.name}')


if __name__ == '__main__':
    main()
