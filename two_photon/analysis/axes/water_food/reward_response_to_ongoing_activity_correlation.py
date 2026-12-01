"""Correlate each cell's reward response with the change in its ongoing activity across the day.

Hunger and thirst week, day 2 (water) and day 4 (food). For each cell, the mean
response to the reward is set against the change in its ITI activity from the
start to the end of the day, up to the last trial used for the axis. One
correlation per mouse and day; the summary plots the mean across mice.
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from os.path import join
from scipy import stats

from core.config import *
from core.mouse import Mouse
from core.experiment_constants import ExperimentConstants

MICE = ALL_MICE
DAYS = 'needs_days'
WEEK = 'needs_week'

PATH = join(RESULTS_PATH, 'satiation', 'response_satiation_correlation')
EDGE_ITIS = 30  # start and end of the day: 30 ITIs each

plt.rcParams['svg.fonttype'] = 'none'


class ResponseSatiationCorrelation(ExperimentConstants):
    """Response-satiation correlation of one mouse, for day 2 and day 4."""

    def __init__(self, mouse, *args, **kwargs):
        ExperimentConstants.__init__(self, *args, **kwargs)
        self.mouse = mouse
        self.days = mouse.days
        self.week_path = self.mouse.week.data_dir_path
        self.sec_hz = mouse.days[0].sec_hz
        self.iti_size = self.sec_hz * 3

    def find_day_data(self, responses, iti, length):
        """Return the cells' responses, and each cell's ITI activity at the end of the day minus the start."""
        x_values = responses
        y_values = []
        for cell in range(len(iti)):
            start = iti.iloc[cell][:self.iti_size * EDGE_ITIS].mean()
            end = iti.iloc[cell][:length * self.iti_size][-self.iti_size * EDGE_ITIS:].mean()
            y_values.append(end - start)
        return x_values, y_values

    def find_last_trial(self, water_trials, food_trials):
        """Return, for day 2 and day 4, the position of the last axis trial among the relevant trials."""
        vector_dict = np.load(join(self.week_path, 'axes', 'axes_vector_neutral.npy'), allow_pickle=True)[()]
        last_trial_water = vector_dict[self.days[1].name]['last_index_vector']
        last_trial_food = vector_dict[self.days[3].name]['last_index_vector']
        length_water = np.where(water_trials == last_trial_water)[0][0]
        length_food = np.where(food_trials == last_trial_food[0])[0][0]
        return length_water, length_food

    def run(self):
        """Return the correlation of day 2 and of day 4."""
        iti_dict = np.load(join(self.week_path, 'axes', f'{self.mouse.name}_iti_dict.npy'), allow_pickle=True)[()]
        dict_responses = np.load(join(self.week_path, 'dict_mean_responses.npy'), allow_pickle=True)[()]
        length_water, length_food = self.find_last_trial(
            iti_dict[self.days[1].name]['relevant_trials'], iti_dict[self.days[3].name]['relevant_trials'])

        day2 = self.find_day_data(
            dict_responses['day_2']['water_reward'], iti_dict[self.days[1].name]['iti_df'], length_water)
        day_4 = self.find_day_data(
            dict_responses['day_4']['food_reward'], iti_dict[self.days[3].name]['iti_df'], length_food)
        print(f'finished data processing {self.mouse.name}')
        return np.corrcoef(day2[0], day2[1])[0, 1], np.corrcoef(day_4[0], day_4[1])[0, 1]


def visualize_mice(mice_corr):
    """Plot the mean correlation of day 2 and day 4 across mice, with every mouse."""
    day2_corr = np.mean([m[0] for m in mice_corr])
    day4_corr = np.mean([m[1] for m in mice_corr])
    day2_sem = np.std([m[0] for m in mice_corr]) / np.sqrt(len(mice_corr))
    day4_sem = np.std([m[1] for m in mice_corr]) / np.sqrt(len(mice_corr))

    _, p_value = stats.ttest_rel([m[0] for m in mice_corr], [m[1] for m in mice_corr])

    plt.figure(figsize=(21, 21))
    plt.suptitle(f'Response-Satiation correlation\npaired t-test (two-tailed): p={p_value:.3g}',
                 fontsize=30)
    plt.bar(['Day2', 'Day4'], [day2_corr, day4_corr], color=['darkblue', 'darkred'],
            yerr=[day2_sem, day4_sem], capsize=10, error_kw={'elinewidth': 2, 'capthick': 2})
    for m in mice_corr:
        plt.plot(['Day2', 'Day4'], m, color='gray')

    plt.xticks(fontsize=15)
    plt.yticks(fontsize=15)
    plt.savefig(join(PATH, 'response_satiation_correlation.svg'))
    plt.savefig(join(PATH, 'response_satiation_correlation.jpg'))
    plt.close()


def main():
    """Compute the correlations of every mouse with a hunger and thirst week, then plot the summary."""
    mice_corr = []
    for mouse_dict in MICE:
        if WEEK in mouse_dict.keys():
            mouse = Mouse(mouse_dict, mouse_dict[DAYS], mouse_dict[WEEK])
            processor = ResponseSatiationCorrelation(mouse)
            mice_corr.append(processor.run())
    visualize_mice(mice_corr)


if __name__ == '__main__':
    main()