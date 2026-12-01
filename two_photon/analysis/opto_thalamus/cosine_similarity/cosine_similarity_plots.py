"""Cosine similarity of every trial of the opto week, one figure per mouse.

Each day is drawn on its own, trial by trial, with the trials under the light marked.
"""
import numpy as np
import matplotlib.pyplot as plt
from os.path import join
from scipy.ndimage import uniform_filter1d

from core.config import *
from core.mouse import Mouse
from core.visualizer import Visualizer
from analysis.opto_thalamus.opto_analyzer import OptoAnalyzer

plt.rcParams['svg.fonttype'] = 'none'

MICE = ALL_OPTO_RELEVANT
REWARDS = ('water', 'food')

PATH = join(RESULTS_PATH, 'opto_thalamus', 'cosine_similarity', 'plots')
NORMALIZED_PATH = join(PATH, 'normalized')
DAY_LABELS = ['Control1', 'Control2', 'Opto']

SMOOTHING_WINDOW = 2  # trials the population vector is smoothed over
N_BL = 20  # trials taken as the baseline of the population vector


class PopulationVectorRewards(Visualizer):
    """Cosine similarity of one mouse, day by day."""

    def __init__(self, mouse, reward, normalized, *args, **kwargs):
        super().__init__(mouse.sec_hz, *args, **kwargs)
        self.mouse = mouse
        self.days = self.mouse.days
        self.week_data = mouse.week.data_dir_path
        self.reward = reward
        self.normalized = normalized
        self.path = NORMALIZED_PATH if normalized else PATH
        if self.reward == 'water':
            self.dict_onsets = join(self.week_data, 'water_licks_onsets.npy')
            self.response = 'drank_index'
        else:
            self.dict_onsets = join(self.week_data, 'food_consumption_onsets.npy')
            self.response = 'ate_index'
        self.opto_analyzer = OptoAnalyzer(self.sec_hz)

    def visualize(self, days_pv):
        """The cosine similarity of every trial of each day, with the light trials in green."""
        plt.figure(figsize=[21, 21])
        plt.suptitle(f'{self.mouse.name} {self.reward} cosine similarity', fontsize=30)

        for day, (corr_values, opto_trials) in enumerate(days_pv):
            plt.subplot(len(days_pv), 1, day + 1)
            plt.title(DAY_LABELS[day], fontsize=25)
            colors = ['green' if i in opto_trials else 'black' for i in range(len(corr_values))]
            plt.scatter(range(len(corr_values)), corr_values, c=colors, s=40)
            plt.plot(uniform_filter1d(corr_values, 5), color='gray')
            plt.axvline(x=opto_trials[0], color='red', linestyle='--')
            plt.axvline(x=opto_trials[-1], color='red', linestyle='--')
            plt.xlabel('Trials', fontsize=16)
            plt.ylabel('cosine similarity', fontsize=16)
            plt.ylim(-0.4, 1.3)

        plt.subplots_adjust(wspace=0.5)
        name_fig = f'{self.mouse.name}_{self.reward}_cosine_similarity.jpg'
        if self.normalized:
            name_fig = f'normalized_{name_fig}'
        plt.savefig(join(self.path, name_fig))
        plt.close()

    def run(self):
        """Plot every day of the week, leaving out second sessions of the same date."""
        days = [day for day in self.days if day.name[-1] != 'b']
        responses = np.load(join(self.week_data, 'dict_mean_responses_per_trial.npy'), allow_pickle=True)[()]
        onsets = np.load(self.dict_onsets, allow_pickle=True)[()]
        days_pv = [self.opto_analyzer.calculate_population_vector(
            days[i], responses[f'day{i + 1}_reward'], onsets[days[i].name][self.response],
            SMOOTHING_WINDOW, N_BL, self.normalized) for i in range(len(days))]

        self.visualize(days_pv)
        print(f'finished data processing {self.mouse.name}')


def main():
    """Plot every mouse of both rewards, normalized and not."""
    for reward in REWARDS:
        week = f'opto_{reward}_week'
        days = f'opto_{reward}_days'
        for mouse_dict in MICE:
            if week not in mouse_dict.keys():
                continue
            # YP83 had a problem towards the end of its opto water day, so it is left out here
            if reward == 'water' and mouse_dict == MOUSE_YP83:
                continue
            mouse = Mouse(mouse_dict, mouse_dict[days], mouse_dict[week])
            for normalized in (False, True):
                PopulationVectorRewards(mouse, reward, normalized).run()


if __name__ == '__main__':
    main()
