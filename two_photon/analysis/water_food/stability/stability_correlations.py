"""Stability of the reward response of every cell, across the days of an opto week.

Sits in water_food/stability/, and reads dict_mean_responses_per_trial.npy from the
week folder. Per mouse it averages the response of every cell over the rewarded
trials before the first opto trigger, and correlates day 2 against day 1 and day 3.
Over mice it summarises those two correlations as bars.
"""
import numpy as np
from os.path import join
from scipy.stats import ttest_rel
import matplotlib.pyplot as plt

from core.config import *
from core.mouse import Mouse
from core.main_analyzer import MainAnalyzer
from core.visualizer import Visualizer

# Keeps the text of the saved svg editable instead of flattening it into paths
plt.rcParams['svg.fonttype'] = 'none'

PATH = join(RESULTS_PATH, 'water_food', 'stability', 'correlations')


class StabilityCorrelations:
    """The correlation of the reward responses of one mouse between its opto days."""

    def __init__(self, mouse, reward):
        self.mouse = mouse
        self.days = [d for d in self.mouse.days if d.name[-1] != 'b']
        self.week = self.mouse.week
        self.sec_hz = mouse.sec_hz
        self.reward = reward
        self.main_analyzer = MainAnalyzer(self.sec_hz)
        self.visualizer = Visualizer(self.sec_hz)
        if reward == 'water':
            self.dict_name = 'water_licks_onsets.npy'
        else:
            self.dict_name = 'food_consumption_onsets.npy'

    def visualize(self, day1, day2, day3):
        """Draw and save the scatter of day 2 against day 1 and against day 3."""
        plt.figure(figsize=(21, 21))
        plt.suptitle(f'{self.mouse.name}', size=30)

        plt.subplot(2, 1, 1)
        self.visualizer.plot_scatter([day2, day1], ['day2', 'day1'], 'days 1-2')

        plt.subplot(2, 1, 2)
        self.visualizer.plot_scatter([day2, day3], ['day2', 'day3'], 'days 2-3')
        plt.savefig(join(PATH, f'{self.reward}_{self.mouse.name}.svg'))
        plt.close()

    def analyze_day(self, day, onsets, responses):
        """The mean response of every cell of one day, over the rewarded trials before the first opto trigger."""
        first_opto = np.where(day.load_data_dict()['cues'] == day.opto_trigger_signal)[0][0]
        if self.reward == 'water':
            n_rewarded = len([i for i in onsets['drank_index'] if i < first_opto])
        else:
            n_rewarded = len([i for i in onsets['ate_index'] if i < first_opto])
        cells_responses = [np.mean(cell[:n_rewarded]) for cell in responses]
        return cells_responses

    def run(self):
        """Correlate the days of this mouse, draw them, and return the two correlations."""
        dict_onsets = np.load(join(self.week.data_dir_path, self.dict_name), allow_pickle=True)[()]
        dict_responses = np.load(join(self.week.data_dir_path, 'dict_mean_responses_per_trial.npy'),
                                 allow_pickle=True)[()]

        day1, day2, day3 = [
            self.analyze_day(day, dict_onsets[day.name], dict_responses[f'day{i + 1}_reward'])
            for i, day in enumerate(self.days)]

        self.visualize(day1, day2, day3)

        return [np.corrcoef(day1, day2)[0, 1], np.corrcoef(day2, day3)[0, 1]]


def summary_mice(correlations, reward):
    """Draw and save the two correlations over mice, a line per mouse."""
    x_labels = ['days 1-2', 'days 2-3']
    vals_1_2 = [m[0] for m in correlations]
    vals_2_3 = [m[1] for m in correlations]
    mean_1_2 = np.mean(vals_1_2)
    mean_2_3 = np.mean(vals_2_3)
    sem_1_2 = np.std(vals_1_2) / np.sqrt(len(vals_1_2))
    sem_2_3 = np.std(vals_2_3) / np.sqrt(len(vals_2_3))
    p_value = ttest_rel(vals_1_2, vals_2_3)[1]  # paired, two-tailed

    plt.figure(figsize=(12, 12))
    plt.title(f'Stability correlations {reward}: p={p_value:.3f}', size=30)

    plt.bar(x_labels, [mean_1_2, mean_2_3],
            yerr=[sem_1_2, sem_2_3], capsize=10,
            error_kw={'elinewidth': 2, 'capthick': 2})
    for mouse in correlations:
        plt.plot(x_labels, mouse, color='gray', alpha=0.5)
    plt.yticks(size=15)
    plt.xticks(size=15)

    plt.savefig(join(PATH, f'summary_{reward}_stability.jpg'))
    plt.savefig(join(PATH, f'summary_{reward}_stability.svg'))
    plt.close()


def main():
    """Correlate the opto days of every mouse with an opto week, and summarise them."""
    for reward in ['water', 'food']:
        all_correlations = []
        week_type = f'opto_{reward}_week'
        days = f'opto_{reward}_days'
        for mouse_dict in ALL_MICE:
            if week_type in mouse_dict:
                mouse = Mouse(mouse_dict, mouse_dict[days], mouse_dict[week_type])
                all_correlations.append(StabilityCorrelations(mouse, reward).run())
                print(f'finished {mouse.name} {reward}')

        summary_mice(all_correlations, reward)


if __name__ == '__main__':
    main()
