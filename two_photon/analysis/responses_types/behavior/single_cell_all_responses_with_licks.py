"""Example cell of the cell types experiment, with the licks of the same trials.

Plots one cell on the water day: its mean response in rewarded, omission and
surprise trials, and below it the lick rate in those trials, both aligned to
the reward onset or to the first lick. The responses and the surprise lag come
from pearson_classification_final.npy, written by
classification/calculate_similarity_by_shape_and_amplitude.py, and the trials
are chosen the same way. Part of responses_types/behavior.
"""
import numpy as np
from os.path import join
import matplotlib.pyplot as plt

from core.config import *
from core.mouse import Mouse
from core.visualizer import Visualizer
from analysis.responses_types.classification.cell_types_analyzer import CellTypesAnalyzer, SEC_BEFORE, SEC_AFTER

plt.rcParams['svg.fonttype'] = 'none'

MOUSE = MOUSE_YP84
DAYS = 'cell_types_days'
WEEK = 'cell_types_week'

CELL = 48
BY_REWARD = True  # align to the reward onset, otherwise to the first lick
PATH = join(RESULTS_PATH, 'cell_types', 'single_cells_examples', 'water_with_licks')


class RewardsPhasesVisualize(Visualizer):
    """Plots the example cell and the licks of one mouse."""

    def __init__(self, mouse):
        super().__init__(mouse.sec_hz)
        self.mouse = mouse
        self.day = mouse.days[0]
        self.week_data = mouse.week.data_dir_path
        self.phase = 'reward_water' if BY_REWARD else 'first_water'
        self.cell = CELL
        self.analyzer = CellTypesAnalyzer(self.sec_hz)

    def visualize(self, chosen_cell, licks, lag):
        """Plot the responses above the lick rates, with the onset marked."""
        reward, omission, surprise = chosen_cell
        reward_licks, omission_licks, surprise_licks = licks
        if lag != 0:
            new_surprise_licks = [np.roll(surprise_licks[0], lag)[:lag], np.roll(surprise_licks[1], lag)[:lag]]
        else:
            new_surprise_licks = surprise_licks

        colors = ['red', 'blue', 'green']
        labels = ['reward', 'omission', 'surprise']
        titles = ['activity', 'licks']

        plt.figure(figsize=(20, 15))
        plt.suptitle(f'{self.mouse.name} {self.phase} cell: {self.cell}', fontsize=30)

        for i_plot, plots in enumerate(
                [[reward, omission, surprise], [reward_licks, omission_licks, new_surprise_licks]]):
            plt.subplot(2, 1, i_plot + 1)
            plt.title(titles[i_plot], fontsize=25)
            for i, activity in enumerate(plots):
                response, std = activity
                plt.plot(response, color=colors[i], linewidth=1.5, label=labels[i])
                plt.fill_between(
                    range(len(response)), response - std, response + std, color=colors[i], alpha=0.1)
            plt.axvline(x=self.sec_hz * SEC_BEFORE, linewidth=1, color='black', linestyle='--')
            self.set_xticks(len(plots[0][0]), x_lines=[self.sec_hz * SEC_BEFORE], intervals=self.sec_hz)
            plt.legend()

        plt.savefig(join(PATH, f'{self.mouse.name}_cell_{self.cell}_{self.phase}.jpg'))
        plt.close()

    def process_day(self):
        """Return the lick rate of the rewarded, omission and surprise trials.

        The trials are the ones the responses were computed on in the
        classification, chosen by CellTypesAnalyzer.select_trials.
        """
        dict_onsets = np.load(join(self.week_data, 'licks_onsets.npy'), allow_pickle=True)[()]
        licks = self.day.load_data_dict()['water_licks']
        onset = 'reward' if BY_REWARD else 'first'

        reward_index, omission_index, surprise_index = self.analyzer.select_trials(dict_onsets)
        onsets_reward = dict_onsets[f'{onset}_drank']
        onsets_omission = dict_onsets[f'{onset}_omission']
        onsets_surprise = dict_onsets[f'{onset}_surprise']

        before = self.sec_hz * SEC_BEFORE
        after = self.sec_hz * SEC_AFTER
        licks_reward = [licks[v][onsets_reward[i] - before:onsets_reward[i] + after]
                        for i, v in enumerate(reward_index)]
        licks_omission = [licks[v][onsets_omission[i] - before:onsets_omission[i] + after]
                          for i, v in enumerate(omission_index)]
        licks_surprise = [licks[v][onsets_surprise[i] - before:onsets_surprise[i] + after]
                          for i, v in enumerate(surprise_index)]

        licks_reward = self.analyzer.calculate_lick_rate(licks_reward)
        licks_omission = self.analyzer.calculate_lick_rate(licks_omission)
        licks_surprise = self.analyzer.calculate_lick_rate(licks_surprise)

        return licks_reward, licks_omission, licks_surprise

    def run(self):
        """Load the cell's responses and lag, and plot them with the licks."""
        cells_classification = np.load(join(self.week_data, 'pearson_classification_final.npy'), allow_pickle=True)[()]
        chosen_cell = [cells_classification[self.phase]['activity'][self.cell][trial][:2] for trial in range(3)]
        lag = cells_classification[self.phase]['lag'][self.cell]
        trials_licks = self.process_day()
        self.visualize(chosen_cell, trials_licks, lag)


def main():
    """Plot the example cell of the example mouse."""
    mouse = Mouse(MOUSE, MOUSE[DAYS], MOUSE[WEEK])
    RewardsPhasesVisualize(mouse).run()
    print(f'finished {mouse.name}')


if __name__ == '__main__':
    main()
