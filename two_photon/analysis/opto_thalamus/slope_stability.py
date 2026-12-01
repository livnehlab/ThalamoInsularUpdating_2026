"""Slope of the reward responses under the light against the responses before it.

A slope of one means the cells kept their responses, and a lower slope means the responses
under the light were smaller than before it.
"""
import numpy as np
import matplotlib.pyplot as plt
from os.path import join
from scipy.stats import ttest_rel

from core.config import *
from core.mouse import Mouse
from core.experiment_constants import ExperimentConstants
from analysis.opto_thalamus.opto_analyzer import N_TRIALS_BEFORE, N_TRIALS_AFTER, MIN_NORMALIZER

plt.rcParams['svg.fonttype'] = 'none'

MICE = OPTO_MICE
REWARDS = ('water', 'food')
ANALYSIS_TYPE = 'end'  # options: 'start' for the immediate effect, 'end' for the long term one

PATH = join(RESULTS_PATH, 'opto_thalamus', 'slopes')
DAY_LABELS = ['control', 'opto']


class SlopeLightAmplitude(ExperimentConstants):
    """Slope of the responses of one mouse, one value per day."""

    def __init__(self, mouse, reward, analysis_type, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.mouse = mouse
        self.days = mouse.days
        self.reward = reward
        self.analysis_type = analysis_type
        self.week_data = mouse.week.data_dir_path
        if reward == 'water':
            self.dict_onsets = join(self.week_data, 'water_licks_onsets.npy')
            self.response = 'drank_index'
        else:
            self.dict_onsets = join(self.week_data, 'food_consumption_onsets.npy')
            self.response = 'ate_index'

    def get_bl_and_light_means(self, responses, index, day):
        """The mean response of every cell before the light, and in the window it is compared to."""
        trials_types = day.load_data_dict()['trials_classification']
        opto_signals = np.where(trials_types == day.opto_trigger)[0]
        n_before = N_TRIALS_BEFORE[self.reward]
        n_after = N_TRIALS_AFTER[self.reward]

        # Both analyses share the same baseline and differ only in the window compared to it
        light_start = len([i for i in index if i < opto_signals[0]])
        light_end = len([i for i in index if i < opto_signals[-1]])

        cells_bl_mean = []
        cells_light_mean = []
        for cell in range(len(responses)):
            bl_mean = np.mean(responses[cell][light_start - n_before:light_start])
            if self.analysis_type == 'start':
                # Immediate: the trials right after the light starts
                light_mean = np.mean(responses[cell][light_start:light_start + n_before])
            else:
                # Long term: the trials from the last light trigger onwards, or the last trials
                # of the day when the light ended too close to its end
                light_period = responses[cell][light_end:light_end + n_after]
                light_mean = np.mean(light_period) if len(light_period) == n_after \
                    else np.mean(responses[cell][-n_after:])

            cells_bl_mean.append(bl_mean)
            cells_light_mean.append(light_mean)

        return cells_bl_mean, cells_light_mean

    def calculate_slope(self, bl_means, light_means):
        """The slope of the cells of one day, their response under the light against before it."""
        slope, _ = np.polyfit(np.array(bl_means), np.array(light_means), 1)
        return slope

    def run(self):
        """The slope of every day of the week, leaving out second sessions of the same date."""
        days = [day for day in self.days if day.name[-1] != 'b']
        dict_amp = np.load(join(self.week_data, 'dict_mean_responses_per_trial.npy'), allow_pickle=True)[()]
        onsets_dict = np.load(self.dict_onsets, allow_pickle=True)[()]

        slopes = []
        for i_day, day in enumerate(days):
            responses = dict_amp[f'day{i_day + 1}_reward']
            index = onsets_dict[day.name][self.response]
            bl_means, light_means = self.get_bl_and_light_means(responses, index, day)
            slopes.append(self.calculate_slope(bl_means, light_means))

        print(f'finished {self.mouse.name}: c1={round(slopes[0], 3)}, '
              f'c2={round(slopes[1], 3)}, opto={round(slopes[2], 3)}')
        return slopes


def barplot_visualize(all_slopes, title):
    """The slope of the first control day and of the opto day, as a ratio of the second control day."""
    normalized = [np.array(mouse) / max(abs(mouse[1]), MIN_NORMALIZER) for mouse in all_slopes]
    mean_by_condition = [np.mean([mouse[day] for mouse in normalized]) for day in [0, 2]]
    sem_by_condition = [np.std([mouse[day] for mouse in normalized]) / np.sqrt(len(normalized))
                        for day in [0, 2]]
    ttest = ttest_rel([mouse[0] for mouse in normalized], [mouse[2] for mouse in normalized])[1] / 2

    plt.title(f'{title}: p={round(ttest, 2)}', size=20)
    plt.bar(DAY_LABELS, mean_by_condition, color=['gray', 'gold'],
            yerr=sem_by_condition, capsize=8, error_kw={'elinewidth': 1.5, 'ecolor': 'black'})
    for mouse in normalized:
        plt.plot([mouse[0], mouse[2]], color='gray')


def summary_mice(all_slopes, reward):
    """One figure of the slopes of every mouse."""
    plt.figure(figsize=[7, 7])
    plt.suptitle(f'All mice {reward} slope by {ANALYSIS_TYPE}', size=20)
    barplot_visualize(all_slopes, 'Slope')
    plt.savefig(join(PATH, f'{reward}_all_mice_{ANALYSIS_TYPE}.jpg'))
    plt.close()


def main():
    """Slopes of every opto mouse, for both rewards."""
    for reward in REWARDS:
        week_type = f'opto_{reward}_week'
        days = f'opto_{reward}_days'
        all_slopes = []
        for mouse_dict in MICE:
            if week_type not in mouse_dict.keys():
                continue
            mouse = Mouse(mouse_dict, mouse_dict[days], mouse_dict[week_type])
            # YP83 had a problem towards the end of its opto water day, so it is left out here
            if mouse.name == 'YP83' and reward == 'water' and ANALYSIS_TYPE == 'end':
                continue
            all_slopes.append(SlopeLightAmplitude(mouse, reward, ANALYSIS_TYPE).run())
        summary_mice(all_slopes, reward)


if __name__ == '__main__':
    main()
