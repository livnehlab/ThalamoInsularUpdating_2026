"""Cosine similarity delta of the two rewards within the needs week.

Every reward is taken from two days of the same week, so the two values of a pair come
from the same mouse.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from os.path import join
from scipy.stats import ttest_rel
from scipy.ndimage import uniform_filter1d
from sklearn.metrics.pairwise import cosine_similarity

from core.config import *
from core.mouse import Mouse
from core.experiment_constants import ExperimentConstants

plt.rcParams['svg.fonttype'] = 'none'

MICE = ALL_MICE
WEEK = 'needs_week'
DAYS = 'needs_days'

PATH = join(RESULTS_PATH, 'opto_thalamus', 'cosine_similarity')
GROUP_LABELS = ['water', 'water_only', 'food', 'food_only']
GROUP_COLORS = ['royalblue', 'darkblue', 'lightcoral', 'darkred']

SMOOTHING_WINDOW = 2  # trials the population vector is smoothed over
N_BL = 15  # trials taken as the baseline, the days of this week being shorter
N_TRIALS = 20  # trials taken from each end of the day, never more than half of it


class PopulationVectorTwoRewardsDelta(ExperimentConstants):
    """Cosine similarity delta of one mouse, one value per day of each reward."""

    def __init__(self, mouse, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.mouse = mouse
        self.week_data = mouse.week.data_dir_path

    def get_shared_constraints(self, responses_a, responses_b):
        """The trials and the timepoints two days share, so both are measured over the same amount."""
        n_trials_a = min(N_TRIALS, int(len(responses_a[0]) / 4))
        n_trials_b = min(N_TRIALS, int(len(responses_b[0]) / 4))
        n_trials = min(n_trials_a, n_trials_b)

        n_timepoints = min(len(responses_a[0]), len(responses_b[0]))
        return n_trials, n_timepoints

    def calculate_delta(self, responses, n_trials, n_timepoints):
        """The population vector at the start of the day against the one at its end."""
        responses_smoothed = pd.DataFrame(
            [uniform_filter1d(responses[cell][:n_timepoints], size=SMOOTHING_WINDOW)
             for cell in range(len(responses))])
        bl = responses_smoothed.iloc[:, :N_BL].mean(axis=1)
        results = [
            cosine_similarity(bl.to_numpy().reshape(1, -1),
                              responses_smoothed[trial].to_numpy().reshape(1, -1))[0][0]
            for trial in range(n_timepoints)]
        return np.mean(results[:n_trials]) - np.mean(results[-n_trials:])

    def run(self):
        """The delta of both days of each reward."""
        dict_responses = np.load(
            join(self.week_data, 'dict_mean_responses_per_trial.npy'), allow_pickle=True)[()]

        raw_water = dict_responses['day_1']['water_reward']
        raw_only_water = dict_responses['day_2']['water_reward']
        raw_food = dict_responses['day_3']['food_reward']
        raw_only_food = dict_responses['day_4']['food_reward']

        water_n_trials, water_n_tp = self.get_shared_constraints(raw_water, raw_only_water)
        food_n_trials, food_n_tp = self.get_shared_constraints(raw_food, raw_only_food)

        responses_water = self.calculate_delta(raw_water, water_n_trials, water_n_tp)
        responses_only_water = self.calculate_delta(raw_only_water, water_n_trials, water_n_tp)
        responses_food = self.calculate_delta(raw_food, food_n_trials, food_n_tp)
        responses_only_food = self.calculate_delta(raw_only_food, food_n_trials, food_n_tp)

        print(f'finished data processing {self.mouse.name}')
        return responses_water, responses_only_water, responses_food, responses_only_food


def mean_mice_delta(water, food, only_water, only_food):
    """The mean delta of every group, with the mice paired over it, and the two rewards tested apart."""
    p_value_water = round(ttest_rel(water, only_water)[1] / 2, 4)
    p_value_food = round(ttest_rel(food, only_food)[1] / 2, 4)

    groups = [water, only_water, food, only_food]
    x_pos = np.arange(len(GROUP_LABELS))
    means = [np.mean(group) for group in groups]
    sems = [np.std(group) / np.sqrt(len(group)) for group in groups]

    plt.figure(figsize=[18, 18])
    plt.suptitle(f'Summary deltas water: {p_value_water}, food: {p_value_food}, within', fontsize=24)
    plt.bar(x_pos, means, color=GROUP_COLORS)
    plt.errorbar(x_pos, means, yerr=sems, fmt='none',
                 color='black', capsize=6, capthick=2, elinewidth=2, zorder=3)

    for i_pair, (reward, reward_only) in enumerate([(water, only_water), (food, only_food)]):
        pair_x = [x_pos[i_pair * 2], x_pos[i_pair * 2 + 1]]
        for mouse in range(len(reward)):
            plt.plot(pair_x, [reward[mouse], reward_only[mouse]], color='gray', linewidth=1, zorder=2)
            plt.scatter(pair_x, [reward[mouse], reward_only[mouse]], color='black', s=40, zorder=3)

    plt.xticks(x_pos, GROUP_LABELS, fontsize=20)
    plt.yticks(fontsize=20)
    plt.ylabel('Cosine similarity delta', fontsize=20)
    plt.axhline(0, color='black', linewidth=0.8, linestyle='--')

    plt.savefig(join(PATH, 'summary_cosine_similarity_deltas_within_week.jpg'))
    plt.savefig(join(PATH, 'summary_cosine_similarity_deltas_within_week.svg'))
    plt.close()


def main():
    """Collect the deltas of every mouse of the needs week and plot them together."""
    water_delta, only_water, food_delta, only_food = [], [], [], []
    for mouse_dict in MICE:
        if WEEK in mouse_dict.keys():
            mouse = Mouse(mouse_dict, mouse_dict[DAYS], mouse_dict[WEEK])
            water, water_only, food, food_only = PopulationVectorTwoRewardsDelta(mouse).run()
            water_delta.append(water)
            only_water.append(water_only)
            food_delta.append(food)
            only_food.append(food_only)

    mean_mice_delta(water_delta, food_delta, only_water, only_food)


if __name__ == '__main__':
    main()
