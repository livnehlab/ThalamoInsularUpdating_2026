"""Example cell of the cell types experiment: its rewarded, omission and surprise responses.

Plots the mean responses of one chosen cell in one phase, as saved in
pearson_classification_final.npy by classification/calculate_similarity_by_shape_and_amplitude.py,
the surprise response already shifted by its lag. Part of responses_types.
"""
import numpy as np
from os.path import join
import matplotlib.pyplot as plt

from core.config import *
from core.mouse import Mouse
from core.visualizer import Visualizer
from analysis.responses_types.classification.cell_types_analyzer import SEC_BEFORE

plt.rcParams['svg.fonttype'] = 'none'

MICE = [MOUSE_YP82]
DAYS = 'cell_types_days'
WEEK = 'cell_types_week'

PATH = join(RESULTS_PATH, 'cell_types', 'single_cells_examples')


class RewardsPhasesVisualize(Visualizer):
    """Plots the example cell of one mouse."""

    def __init__(self, mouse):
        super().__init__(mouse.sec_hz)
        self.mouse = mouse
        self.week_data = mouse.week.data_dir_path
        # ['first_water', 'last_water', 'reward_water', 'food_lick', 'food_cue', 'food_reward']
        self.phase = 'reward_water'
        self.cell = 205

    def visualize(self, chosen_cell):
        """Plot the three responses with their error bands, the onset marked."""
        colors = ['red', 'blue', 'green']
        labels = ['reward', 'omission', 'surprise']

        plt.figure(figsize=(10, 10))
        plt.title(f'{self.mouse.name} {self.phase} cell: {self.cell}')
        for i, activity in enumerate(chosen_cell):
            response, std = activity
            plt.plot(response, color=colors[i], linewidth=1.5, label=labels[i])
            plt.fill_between(
                range(len(response)), response - std, response + std, color=colors[i], alpha=0.1)
        onset = self.sec_hz * SEC_BEFORE
        plt.axvline(x=onset, linewidth=1, color='black', linestyle='--')
        self.set_xticks(len(chosen_cell[0][0]), x_lines=[onset], intervals=self.sec_hz)
        plt.legend()

        plt.savefig(join(PATH, f'{self.mouse.name}_cell_{self.cell}_{self.phase}.jpg'))
        plt.close()

    def run(self):
        """Load the cell's responses in the chosen phase and plot them."""
        cells_classification = np.load(join(self.week_data, 'pearson_classification_final.npy'), allow_pickle=True)[()]
        chosen_cell = [cells_classification[self.phase]['activity'][self.cell][trial][:2] for trial in range(3)]
        self.visualize(chosen_cell)


def main():
    """Plot the example cell of the example mouse."""
    for mouse_dict in MICE:
        mouse = Mouse(mouse_dict, mouse_dict[DAYS], mouse_dict[WEEK])
        RewardsPhasesVisualize(mouse).run()
        print(f'finished {mouse.name}')


if __name__ == '__main__':
    main()
