"""Heatmaps of the reward response of every cell, over the needs week.

Sits in water_food/, which reads the dictionaries built in mean_responses_dict/.
Draws one panel per day and reward, every cell a row, aligned on the reward the
mouse took, with the cells ordered by their response on one chosen day so the
same order carries across all the panels.
"""
import numpy as np
import pandas as pd
import seaborn as sns
from os.path import join
import matplotlib.pyplot as plt
from multiprocessing import Pool
from matplotlib.colors import TwoSlopeNorm
plt.rcParams['svg.fonttype'] = 'none'

from core.config import *
from core.mouse import Mouse
from core.visualizer import Visualizer
from core.main_analyzer import MainAnalyzer

MICE = ALL_MICE
WEEK = 'needs_week'
DAYS = 'needs_days'

N_TRIALS = 30  # taken from the start of each day

PATH = join(RESULTS_PATH, 'water_food', 'rewards_heatmap')
SEC_BEFORE_ONSET = 3


class HeatmapsRewards:
    """The reward responses of one mouse, as a heatmap per day and reward."""

    def __init__(self, mouse):
        self.mouse = mouse
        self.onsets_path = join(mouse.week.data_dir_path, 'rewards_indexes_onsets.npy')
        self.days = self.mouse.days
        self.sec_hz = mouse.sec_hz
        self.main_analyzer = MainAnalyzer(self.sec_hz)
        self.visualizer = Visualizer(self.sec_hz, sec_pre_trial=SEC_BEFORE_ONSET)

    def single_plot_config(self, df, color, title):
        """Draw one panel, with the alignment point marked and the axis in seconds."""
        plt.title(title, fontsize=25)
        if len(df):
            min_value = df.min().min() * 0.4
            max_value = df.max().max() * 0.4
            img = plt.imshow(df, cmap=color, norm=TwoSlopeNorm(vmin=min_value, vcenter=0, vmax=max_value),
                             aspect='auto', interpolation='nearest', rasterized=True)
            plt.colorbar(img)
            plt.axvline(x=3 * self.sec_hz, linewidth=1, color='black', linestyle='--')
            plt.xticks(fontsize=20)
            self.visualizer.set_xticks(len(df.iloc[0]))

    def visualize(self, all_days_responses, reward_type):
        """Draw and save the panels of one cell order."""
        color = sns.diverging_palette(255, 10, sep=120, n=100, as_cmap=True)

        plt.figure(figsize=(24, 24))
        plt.suptitle(f'{self.mouse.name} - by {reward_type}', size=30)
        for i, name in enumerate(['Water1', 'Water2', 'Water3', 'Food1', 'Food3', 'Food4']):
            plt.subplot(2, 3, i + 1)
            self.single_plot_config(all_days_responses[i], color, name)

        plt.savefig(join(PATH, f'{self.mouse.name}_{reward_type}_rewards_heatmaps.jpg'))
        plt.close()

    def sort_responses(self, df):
        """The cells of one panel, ordered by their mean response to the alignment point."""
        mean_values = df.iloc[:, round(self.sec_hz * 3): round(5 * self.sec_hz)].mean(axis=1)
        sorted_df = df.assign(mean=mean_values).sort_values('mean')
        sorted_df = sorted_df.drop('mean', axis=1)
        return sorted_df.index

    def align_by_rewards(self, cell, index, onsets):
        """The mean response of one cell, every trial aligned on its own onset.

        Every trial is first baseline subtracted by its own pre-trial mean, then cut
        to a window around the onset of that trial, and the trials are averaged.
        """
        all_trials = self.main_analyzer.load_trials_by_index(index, cell)
        bl_sub = all_trials.sub(all_trials.iloc[:, :self.main_analyzer.frames_pre_trial].mean(axis=1), axis=0)
        rewards_responses = pd.DataFrame(
            [bl_sub.iloc[t][onsets[t] - 3 * self.sec_hz: onsets[t] + 4 * self.sec_hz].values
             for t in range(len(bl_sub))])
        return rewards_responses.mean(axis=0)

    def load_day_rewards(self, day_i, index_dict):
        """The water and the food responses of every cell of one day.

        A reward the mouse took on five trials or fewer is left as an empty frame.
        """
        day = self.days[day_i]
        data = day.load_data_dict()
        cells = self.main_analyzer.min_max_normalization(data['cells'])

        water_responses = []
        food_responses = []

        with Pool() as pool:
            if len(index_dict['index_ate_full']) > 5:
                onsets_food = index_dict['onsets_ate_full']
                food_responses = pool.starmap(
                    self.align_by_rewards, [(cell, index_dict['index_ate_full'][:N_TRIALS],
                                             onsets_food[:N_TRIALS]) for cell in cells])

            if len(index_dict['index_drank']) > 5:
                onsets_drank = index_dict['onsets_drank']
                water_responses = pool.starmap(
                    self.align_by_rewards, [(cell, index_dict['index_drank'][:N_TRIALS],
                                             onsets_drank[:N_TRIALS]) for cell in cells])

        return pd.DataFrame(water_responses), pd.DataFrame(food_responses)

    def run(self):
        """Build the panels of the week and save them ordered by water and by food."""
        dict_onsets = np.load(self.onsets_path, allow_pickle=True)[()]
        day1, day2, day3, day4 = [self.load_day_rewards(day, dict_onsets[f'day_{day + 1}']) for day in range(4)]
        relevant_responses = [day1[0], day2[0], day3[0], day1[1], day3[1], day4[1]]
        water_order = self.sort_responses(day2[0])
        reordered_by_water = [pd.DataFrame([response.iloc[i] for i in water_order])
                              if len(response) else [] for response in relevant_responses]
        food_order = self.sort_responses(day4[1])
        reordered_by_food = [pd.DataFrame([response.iloc[i] for i in food_order])
                             if len(response) else [] for response in relevant_responses]

        self.visualize(reordered_by_water, 'water')
        self.visualize(reordered_by_food, 'food')

        print(f'finished figures creation for {self.mouse.name}')


def main():
    """Draw the reward heatmaps of every mouse of the needs experiment."""
    for mouse_dict in MICE:
        if WEEK in mouse_dict:
            mouse = Mouse(mouse_dict, mouse_dict[DAYS], mouse_dict[WEEK])
            processor = HeatmapsRewards(mouse)
            processor.run()


if __name__ == '__main__':
    main()