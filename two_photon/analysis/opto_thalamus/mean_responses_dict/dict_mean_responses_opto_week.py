"""Mean reward response of every cell, for the opto weeks.

Only the first two days of the week are included, since the dictionary feeds the
modulation index between weeks.
"""
import numpy as np
import pandas as pd
from os.path import join
from multiprocessing import Pool

from core.config import *
from core.mouse import Mouse
from core.main_analyzer import MainAnalyzer
from core.experiment_constants import ExperimentConstants

MICE = OPTO_MICE
REWARDS = ('water', 'food')

N_TRIALS = 30  # taken from the start of each day, which always holds more

SEC_RESPONSE_WINDOW = 2  # seconds averaged from each onset onwards


class DictMeanResponses(ExperimentConstants):
    """Builder of the mean responses dictionary of one mouse, from the onsets dictionary of its week."""

    def __init__(self, mouse, n_trials, reward):
        super().__init__()
        self.mouse = mouse
        self.days = self.mouse.days
        self.sec_hz = mouse.sec_hz
        self.n_trials = n_trials
        self.reward = reward
        self.week_data = mouse.week.data_dir_path
        self.main_analyzer = MainAnalyzer(self.sec_hz)
        self.frames_pre_trial = self.main_analyzer.frames_pre_trial
        self.frames_response_window = int(self.sec_hz * SEC_RESPONSE_WINDOW)
        if reward == 'water':
            self.dict_name = 'water_licks_onsets.npy'
        else:
            self.dict_name = 'food_consumption_onsets.npy'

    def save_data(self, days_responses):
        """Save the reward responses of every day into one dictionary."""
        mean_responses = {}
        for i_day, day_responses in enumerate(days_responses):
            mean_responses[f'day_{i_day + 1}'] = {
                'reward': day_responses
            }
        np.save(join(self.week_data, 'dict_mean_responses.npy'), mean_responses)

    def select_mean_responses(self, cell, index, onsets):
        """Mean response of one cell, from the onset of every trial in index."""
        all_trials = self.main_analyzer.load_trials_by_index(index, cell)
        bl_sub = all_trials.sub(all_trials.iloc[:, :self.frames_pre_trial].mean(axis=1), axis=0)
        rewards_responses = pd.DataFrame([bl_sub.iloc[t][onsets[t]: onsets[t] + self.frames_response_window].values
                                          for t in range(len(bl_sub))])
        return rewards_responses.mean(axis=0).mean()

    def analyze_rewards(self, day, index_dict):
        """Reward response of every cell of one day, from that day's entry of the onsets dictionary."""
        day_data = day.load_data_dict()
        cells = self.main_analyzer.min_max_normalization(day_data['cells'])

        if self.reward == 'water':
            index = index_dict['drank_index'][:self.n_trials]
            onsets_reward = index_dict['reward_drank'][:self.n_trials]
        else:
            index = index_dict['ate_index'][:self.n_trials]
            onsets_reward = index_dict['reward_ate'][:self.n_trials]

        with Pool() as pool:
            rewards = pool.starmap(self.select_mean_responses, [(cell, index, onsets_reward) for cell in cells])

        return rewards

    def run(self):
        """Analyse the first two days of the week, leaving out second sessions of the same date."""
        dict_responses = np.load(join(self.week_data, self.dict_name), allow_pickle=True)[()]
        relevant_days = [day for day in self.days if day.name[-1] != 'b'][:2]
        days_responses = [self.analyze_rewards(day, dict_responses[day.name]) for day in relevant_days]
        self.save_data(days_responses)

        print(f'finished data processing {self.mouse.name}')


def main():
    """Build the dictionary of every opto mouse, for both rewards."""
    for reward in REWARDS:
        week = f'opto_{reward}_week'
        days = f'opto_{reward}_days'
        for mouse_dict in MICE:
            if week in mouse_dict.keys():
                mouse = Mouse(mouse_dict, mouse_dict[days], mouse_dict[week])
                dict_builder = DictMeanResponses(mouse, N_TRIALS, reward)
                dict_builder.run()


if __name__ == '__main__':
    main()
