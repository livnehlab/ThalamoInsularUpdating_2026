"""Mean response of every cell, trial by trial, for the opto weeks.

Every day, second sessions of the same date included, holds a reward entry.
"""
import numpy as np
from os.path import join
from multiprocessing import Pool

from core.config import *
from core.mouse import Mouse
from core.main_analyzer import MainAnalyzer
from core.experiment_constants import ExperimentConstants

MICE = ALL_MICE
REWARDS = ('water', 'food')

SEC_RESPONSE_WINDOW = 2  # seconds averaged from each onset onwards


class DictResponsesPerTrial(ExperimentConstants):
    """Builder of the per-trial responses dictionary of one mouse, from the onsets dictionary of its week."""

    def __init__(self, mouse, reward):
        super().__init__()
        self.mouse = mouse
        self.days = self.mouse.days
        self.sec_hz = mouse.sec_hz
        self.reward = reward
        self.week_data = mouse.week.data_dir_path
        self.main_analyzer = MainAnalyzer(self.sec_hz)
        self.frames_pre_trial = self.main_analyzer.frames_pre_trial
        self.frames_response_window = int(self.sec_hz * SEC_RESPONSE_WINDOW)
        if reward == 'water':
            self.dict_onsets = join(self.week_data, 'water_licks_onsets.npy')
        else:
            self.dict_onsets = join(self.week_data, 'food_consumption_onsets.npy')

    def day_keys(self):
        """Key of every day: its number in the week, with a 'b' for a second session of the same date."""
        keys = []
        day_number = 0
        for day in self.days:
            if day.name[-1] == 'b':
                keys.append(f'day{day_number}b')
            else:
                day_number += 1
                keys.append(f'day{day_number}')
        return keys

    def save_data(self, days_responses):
        """Save the responses of every day into one dictionary, keyed by day and by response."""
        responses_per_trial = {}
        for day_key, day_responses in zip(self.day_keys(), days_responses):
            for response_name, responses in day_responses.items():
                responses_per_trial[f'{day_key}_{response_name}'] = responses
        np.save(join(self.week_data, 'dict_mean_responses_per_trial.npy'), responses_per_trial)

    def select_mean_responses(self, cell, index, onsets):
        """Mean response of one cell in every trial of index, from the onset of that trial."""
        all_trials = self.main_analyzer.load_trials_by_index(index, cell)
        bl_sub = all_trials.sub(all_trials.iloc[:, :self.frames_pre_trial].mean(axis=1), axis=0)
        return [bl_sub.iloc[t][onsets[t]: onsets[t] + self.frames_response_window].mean()
                for t in range(len(bl_sub))]

    def analyze_rewards(self, day, index_dict):
        """Reward response of every cell of one day."""
        day_data = day.load_data_dict()
        cells = self.main_analyzer.min_max_normalization(day_data['cells'])

        if self.reward == 'water':
            index = index_dict['drank_index']
            onsets_reward = index_dict['reward_drank']
        else:
            index = index_dict['ate_index']
            onsets_reward = index_dict['reward_ate']

        with Pool() as pool:
            responses = {
                'reward': pool.starmap(self.select_mean_responses, [(cell, index, onsets_reward) for cell in cells])
            }

        return responses

    def run(self):
        """Analyse every day of the week and save their responses."""
        onsets_dict = np.load(self.dict_onsets, allow_pickle=True)[()]
        days_responses = [self.analyze_rewards(day, onsets_dict[day.name]) for day in self.days]
        self.save_data(days_responses)

        print(f'finished data processing {self.mouse.name}')


def main():
    """Build the dictionary of every mouse that has an opto week, for both rewards."""
    for reward in REWARDS:
        week = f'opto_{reward}_week'
        days = f'opto_{reward}_days'
        for mouse_dict in MICE:
            if week in mouse_dict.keys():
                mouse = Mouse(mouse_dict, mouse_dict[days], mouse_dict[week])
                dict_builder = DictResponsesPerTrial(mouse, reward)
                dict_builder.run()


if __name__ == '__main__':
    main()
