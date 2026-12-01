"""Reward response of every cell, trial by trial, over the needs week.

Sits in water_food/mean_responses_dict/, which builds the dictionaries the rest of
water_food/ reads. Saves one response per cell per trial, for the water reward and
for the food reward of each day, into dict_mean_responses_per_trial.npy in the week
folder.
"""
import numpy as np
from os.path import join
from multiprocessing import Pool

from core.config import *
from core.mouse import Mouse
from core.main_analyzer import MainAnalyzer

MICE = ALL_MICE
WEEK = 'needs_week'
DAYS = 'needs_days'

# Keys of the saved dictionary, one per day of the needs week. The fourth day was
# recorded in two sessions, which stay apart as day_4 and day_4b.
DAY_NAMES = ['day_1', 'day_2', 'day_3', 'day_4', 'day_4b']

# Seconds after the reward onset averaged into the response of that trial
RESPONSE_SEC = 2


class DictResponsesPerTrial:
    """The reward response of every cell of one mouse, trial by trial."""

    def __init__(self, mouse):
        self.mouse = mouse
        self.days = self.mouse.days
        self.sec_hz = mouse.sec_hz
        self.week_data = mouse.week.data_dir_path
        self.main_analyzer = MainAnalyzer(self.sec_hz)
        self.onsets_path = join(mouse.week.data_dir_path, 'rewards_indexes_onsets.npy')

    def save_data(self, days_responses, days_names):
        """Save the responses of every day into the dictionary of the week."""
        dict_responses = {}

        for day in range(len(days_responses)):
            dict_responses[days_names[day]] = {
                'water_reward': days_responses[day][0],
                'food_reward': days_responses[day][1]
            }

        np.save(join(self.week_data, 'dict_mean_responses_per_trial.npy'), dict_responses)

    def select_mean_responses(self, cell, index, onsets):
        """The response of one cell to the reward, one value per trial.

        Every trial is first baseline subtracted by its own pre-trial mean, and the
        response is the mean of the frames following the reward onset of that trial.
        """
        all_trials = self.main_analyzer.load_trials_by_index(index, cell)
        bl_sub = all_trials.sub(all_trials.iloc[:, :self.main_analyzer.frames_pre_trial].mean(axis=1), axis=0)
        rewards_responses = [bl_sub.iloc[t][onsets[t]: onsets[t] + RESPONSE_SEC * self.sec_hz].mean()
                             for t in range(len(bl_sub))]
        return rewards_responses

    def analyze_rewards(self, day, index_dict):
        """The water and the food responses of every cell of one day.

        A reward the mouse took on three trials or fewer is left as an empty list.
        """
        day_data = day.load_data_dict()
        cells = self.main_analyzer.min_max_normalization(day_data['cells'])

        water_rewards, food_rewards = [], []

        with Pool() as pool:
            if len(index_dict['index_drank']) > 3:
                index = index_dict['index_drank']
                onsets_reward = index_dict['onsets_drank']
                water_rewards = pool.starmap(self.select_mean_responses,
                                             [(cell, index, onsets_reward) for cell in cells])

            if len(index_dict['index_ate_full']) > 3:
                index = index_dict['index_ate_full']
                onsets_reward = index_dict['onsets_ate_full']
                food_rewards = pool.starmap(self.select_mean_responses,
                                            [(cell, index, onsets_reward) for cell in cells])

        return water_rewards, food_rewards

    def run(self):
        """Go over the days of the week and save their responses."""
        dict_onsets = np.load(self.onsets_path, allow_pickle=True)[()]
        days_responses = []
        for day_i, day in enumerate(self.days[:5]):
            days_responses.append(self.analyze_rewards(day, dict_onsets[DAY_NAMES[day_i]]))
            print(f'finished day {day.name}')

        self.save_data(days_responses, DAY_NAMES)

        print(f'finished data processing {self.mouse.name}')


def main():
    """Build the per-trial response dictionary of every mouse of the needs experiment."""
    for mouse_dict in MICE:
        if WEEK in mouse_dict.keys():
            mouse = Mouse(mouse_dict, mouse_dict[DAYS], mouse_dict[WEEK])
            processor = DictResponsesPerTrial(mouse)
            processor.run()


if __name__ == '__main__':
    main()
