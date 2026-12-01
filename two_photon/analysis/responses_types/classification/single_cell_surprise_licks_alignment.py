"""Example cells: surprise responses shifted by their lag to the reward response.

For one chosen cell (CELL) on the thirsty day, plots the mean response and the lick rate of
rewarded and surprise trials from the trial start, before and after shifting
the surprise trials by the lag saved for the cell in
pearson_classification_final.npy. The reward onset phase lag is used, since
the water is taken almost at the cue offset. Example figures only; nothing
reads them. Part of responses_types/classification.
"""
import numpy as np
import pandas as pd
from os.path import join
from multiprocessing import Pool
import matplotlib.pyplot as plt

from core.config import *
from core.mouse import Mouse
from core.visualizer import Visualizer
from analysis.responses_types.classification.cell_types_analyzer import CellTypesAnalyzer

plt.rcParams['svg.fonttype'] = 'none'

MICE = [MOUSE_YP83]
DAYS = 'cell_types_days'
WEEK = 'cell_types_week'

CELL = 39  # the cell to plot; choose any cell below MAX_CELLS
MAX_CELLS = 200
TRIAL_SEC = 10
PATH = join(RESULTS_PATH, 'responses_types', 'aligned_surprise')


class SurpriseAlignment(Visualizer):
    """Plots the reward and lag-shifted surprise responses of one mouse."""

    def __init__(self, mouse):
        super().__init__(mouse.sec_hz)
        self.mouse = mouse
        self.day = mouse.days[0]
        self.week_data = mouse.week.data_dir_path
        self.analyzer = CellTypesAnalyzer(self.sec_hz)

    def single_plot_config(self, responses, color, label):
        """Plot one mean trace with its error band."""
        mean, std = responses
        plt.plot(mean, color=color, label=label)
        plt.fill_between(np.arange(len(mean)), mean - std, mean + std, color=color, alpha=0.2)

    def full_subplot_config(self, rewards, surprises, title):
        """Plot the reward and surprise traces, with the cue onset and offset marked."""
        plt.title(title, fontsize=25)
        self.single_plot_config(rewards, 'darkblue', 'reward')
        self.single_plot_config(surprises, 'darkred', 'surprise')
        plt.axvline(x=self.sec_hz * self.sec_pre_trial, color='black', linestyle='--')
        plt.axvline(x=self.sec_hz * (self.sec_pre_trial + self.cue_duration), color='black', linestyle='--')
        self.set_xticks(len(rewards[0]))
        plt.legend(fontsize=20)

    def visualize(self, reward_responses, surprise_responses, reward_licks, surprise_licks, lag, cell_i):
        """Save the original and the shifted responses and licks of one cell."""
        if lag != 0:
            new_surprise_responses = [np.roll(surprise_responses[0], lag)[:lag],
                                      np.roll(surprise_responses[1], lag)[:lag]]
            new_surprise_licks = [np.roll(surprise_licks[0], lag)[:lag], np.roll(surprise_licks[1], lag)[:lag]]
        else:
            new_surprise_responses = surprise_responses
            new_surprise_licks = surprise_licks

        plt.figure(figsize=[18, 12])
        plt.suptitle(f'{self.mouse.name} cell: {cell_i}, lag: {lag}, reward alignment', fontsize=30)

        plt.subplot(2, 2, 1)
        self.full_subplot_config(reward_responses, surprise_responses, 'Original responses')

        plt.subplot(2, 2, 2)
        self.full_subplot_config(reward_responses, new_surprise_responses, 'Aligned responses')

        plt.subplot(2, 2, 3)
        self.full_subplot_config(reward_licks, surprise_licks, 'Original licks')

        plt.subplot(2, 2, 4)
        self.full_subplot_config(reward_licks, new_surprise_licks, 'Aligned licks')

        plt.savefig(join(PATH, f'{self.mouse.name}_cell_{cell_i}.svg'))
        plt.savefig(join(PATH, f'{self.mouse.name}_cell_{cell_i}.jpg'))
        plt.close()

    def cell_mean_activity(self, cell, index):
        """Mean and SEM of one cell over the given trials, baseline subtracted."""
        all_trials = self.day.main_analyzer.load_trials_by_index(index, cell)
        bl_sub = all_trials.sub(all_trials.iloc[:, :self.sec_hz * self.sec_pre_trial].mean(axis=1), axis=0)
        rewards_responses = pd.DataFrame(
            [bl_sub.iloc[i, :self.sec_hz * TRIAL_SEC].values for i in range(len(bl_sub))])
        return rewards_responses.mean(axis=0), rewards_responses.std(axis=0, ddof=0) / np.sqrt(len(index))

    def process_day(self):
        """Mean responses of the first MAX_CELLS cells and the lick rates."""
        dict_onsets = np.load(join(self.week_data, 'licks_onsets.npy'), allow_pickle=True)[()]
        day_data = self.day.load_data_dict()
        licks = day_data['water_licks']
        cells = self.day.main_analyzer.min_max_normalization(day_data['cells'][:MAX_CELLS])

        reward_index, _, surprise_index = self.analyzer.select_trials(dict_onsets)
        licks_reward = self.analyzer.calculate_lick_rate([licks[v][:self.sec_hz * TRIAL_SEC] for v in reward_index])
        licks_surprise = self.analyzer.calculate_lick_rate(
            [licks[v][:self.sec_hz * TRIAL_SEC] for v in surprise_index])
        with Pool() as pool:
            reward_responses = pool.starmap(
                self.cell_mean_activity, [(cell, reward_index) for cell in cells])
            surprise_responses = pool.starmap(
                self.cell_mean_activity, [(cell, surprise_index) for cell in cells])

        return reward_responses, surprise_responses, licks_reward, licks_surprise

    def run(self):
        """Plot CELL with the lag saved for the reward onset phase."""
        lags = np.load(join(self.week_data, 'pearson_classification_final.npy'),
                       allow_pickle=True)[()]['reward_water']['lag']
        reward_responses, surprise_responses, reward_licks, surprise_licks = self.process_day()
        self.visualize(reward_responses[CELL], surprise_responses[CELL], reward_licks, surprise_licks, lags[CELL], CELL)


def main():
    """Plot the example cell of the example mouse."""
    for mouse_dict in MICE:
        mouse = Mouse(mouse_dict, mouse_dict[DAYS], mouse_dict[WEEK])
        SurpriseAlignment(mouse).run()
        print(f'finished {mouse.name}')


if __name__ == '__main__':
    main()
