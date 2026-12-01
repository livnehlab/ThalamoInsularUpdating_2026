"""Mean reward response of every cell, over the needs week.

Sits in water_food/mean_responses_dict/, which builds the dictionaries the rest of
water_food/ reads. Saves one value per cell for the water and for the food reward
of every day of the week, into dict_mean_responses.npy in the week folder.
"""
import numpy as np
import pandas as pd
from os.path import join
from multiprocessing import Pool

from core.config import *
from core.mouse import Mouse
from core.main_analyzer import MainAnalyzer

MICE = ALL_MICE
WEEK = 'needs_week'
DAYS = 'needs_days'
N_TRIALS = 30  # taken from the start of each day

# One key per day of the needs week, used both to read the onsets dictionary and to
# save this one. The fourth day was recorded in two sessions, which stay apart as
# day_4 and day_4b.
DAY_NAMES = ['day_1', 'day_2', 'day_3', 'day_4', 'day_4b']


class DictMeanResponses:
    """The mean reward response of every cell of one mouse, per day."""

    def __init__(self, mouse, n_trials):
        self.mouse = mouse
        self.days = self.mouse.days
        self.sec_hz = mouse.sec_hz
        self.n_trials = n_trials
        self.week_data = mouse.week.data_dir_path
        self.main_analyzer = MainAnalyzer(self.sec_hz)
        self.onsets_path = join(mouse.week.data_dir_path, 'rewards_indexes_onsets.npy')

    def save_data(self, days_responses):
        """Save the responses of every day into the dictionary of the week."""
        dict_responses = {}

        for day in range(len(days_responses)):
            water, food = days_responses[day]
            dict_responses[DAY_NAMES[day]] = {
                'water_reward': water,
                'food_reward': food
            }

        np.save(join(self.week_data, 'dict_mean_responses.npy'), dict_responses)

    def select_mean_responses(self, cell, index, onsets):
        """The mean response of one cell, over the trials in index.

        Every trial is first baseline subtracted by its own pre-trial mean, and the
        response is the mean of the frames following the onset of that trial,
        averaged over trials.
        """
        all_trials = self.main_analyzer.load_trials_by_index(index, cell)
        bl_sub = all_trials.sub(all_trials.iloc[:, :self.main_analyzer.frames_pre_trial].mean(axis=1), axis=0)
        rewards_responses = pd.DataFrame([bl_sub.iloc[t][onsets[t]: onsets[t] + 2 * self.sec_hz].values
                                          for t in range(len(bl_sub))])
        return rewards_responses.mean(axis=0).mean()

    def analyze_rewards(self, day, index_dict):
        """The water and the food reward responses of every cell of one day.

        A reward the mouse took on ten trials or fewer is left as an empty list, so a
        day carrying one reward only comes back empty for the other.
        """
        day_data = day.load_data_dict()
        cells = self.main_analyzer.min_max_normalization(day_data['cells'])

        water_rewards, food_rewards = [], []

        with Pool() as pool:
            if len(index_dict['index_drank']) > 10:
                index = index_dict['index_drank'][:self.n_trials]
                onsets_reward = index_dict['onsets_drank'][:self.n_trials]
                water_rewards = pool.starmap(self.select_mean_responses,
                                             [(cell, index, onsets_reward) for cell in cells])

            if len(index_dict['index_ate_full']) > 10:
                index = index_dict['index_ate_full'][:self.n_trials]
                onsets_reward = index_dict['onsets_ate_full'][:self.n_trials]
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

        self.save_data(days_responses)

        print(f'finished data processing {self.mouse.name}')


def main():
    """Build the mean response dictionary of every mouse of the needs experiment."""
    for mouse_dict in MICE:
        if WEEK in mouse_dict:
            mouse = Mouse(mouse_dict, mouse_dict[DAYS], mouse_dict[WEEK])
            processor = DictMeanResponses(mouse, N_TRIALS)
            processor.run()


if __name__ == '__main__':
    main()
