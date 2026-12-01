"""Mean response of every cell in every trial, in the cell's best phase.

The best fitting phase of each cell comes from cell_types_classification.npy,
written by classify_into_responses_types.py. For every rewarded, omission and
surprise trial, the mean response over WINDOW_SEC from that phase's onset is
taken, baseline subtracted. All trials of the session are used, so the change
along the session can be followed. Saved to dict_mean_responses_per_trial.npy
in the week data folder and read by the change_in_satiation scripts. Part of
responses_types/classification.
"""
import numpy as np
from os.path import join
from multiprocessing import Pool

from core.config import *
from core.mouse import Mouse
from core.experiment_constants import ExperimentConstants
from core.main_analyzer import MainAnalyzer

DAYS = 'cell_types_days'
WEEK = 'cell_types_week'

WINDOW_SEC = 2
FOOD_CUE_ONSET_SEC = 4
OMISSION_REWARD_SEC = 4  # where the reward would have come in a water omission trial
MIN_TRIALS = 3


class DictMeanResponses(ExperimentConstants):
    """Per trial mean responses of one mouse, per day and trial type."""

    def __init__(self, mouse):
        super().__init__(sec_hz=mouse.sec_hz)
        self.mouse = mouse
        self.days = mouse.days
        self.week_data = mouse.week.data_dir_path

    def select_mean_responses(self, cell, index, start):
        """Mean of one cell over WINDOW_SEC from start, in every trial of index.

        Returns an empty list when there are MIN_TRIALS trials or fewer.
        """
        if len(index) <= MIN_TRIALS:
            return []
        all_trials = MainAnalyzer.load_trials_by_index(index, cell)
        bl_sub = all_trials.sub(all_trials.iloc[:, :self.sec_hz * self.sec_pre_trial].mean(axis=1), axis=0)
        window = self.sec_hz * WINDOW_SEC
        return [bl_sub.iloc[t][start[t]: start[t] + window].mean() for t in range(len(bl_sub))]

    def find_water_omissions(self, day, day_data, last_reward):
        """Water omission trials before the last drank trial, with their phase onsets.

        Every omission trial is kept, licked or not. The onsets are the first
        lick, the first lick from OMISSION_REWARD_SEC on (the reward onset)
        and the last lick; a trial without licks there gets OMISSION_REWARD_SEC.
        """
        omission_frame = self.sec_hz * OMISSION_REWARD_SEC
        index_omission = np.where(day_data['trials_classification'] == day.omission_water)[0]
        licks = day_data['water_licks']
        relevant_index = [i for i in index_omission if i < last_reward]

        first_lick, reward_onset, licks_offset = [], [], []
        for trial_i in relevant_index:
            trial_licks = np.where(np.array(licks[trial_i]) == 1)[0]
            if len(trial_licks) > 0:
                first_lick.append(trial_licks[0])
                licks_offset.append(trial_licks[-1])
                late_licks = [i for i in trial_licks if i >= omission_frame]
                reward_onset.append(late_licks[0] if late_licks else omission_frame)
            else:
                first_lick.append(omission_frame)
                reward_onset.append(omission_frame)
                licks_offset.append(omission_frame)

        return relevant_index, [first_lick, reward_onset, licks_offset]

    def trial_types(self, day, day_data, reward):
        """Trials and phase onsets of the rewarded, omission and surprise trials of one day.

        The onsets of the three phases are ordered as the phases in
        classify_into_responses_types.py: first lick, reward onset and last lick
        on the thirsty day, first lick, cue and reward onset on the hungry day.
        All omission trials are used on both days, licked or not.
        """
        trial_types = []
        if reward == 'water':
            onsets_dict = np.load(join(self.week_data, 'licks_onsets.npy'), allow_pickle=True)[()]
            for index_key, name in [['drank_index', 'drank'], ['surprise_index', 'surprise']]:
                onsets = [onsets_dict[f'{phase}_{name}'] for phase in ['first', 'reward', 'offset']]
                trial_types.append([onsets_dict[index_key], onsets])
            trial_types.insert(1, list(self.find_water_omissions(day, day_data, onsets_dict['drank_index'][-1])))

        else:
            onsets_dict = np.load(join(self.week_data, 'food_onsets.npy'), allow_pickle=True)[()]
            cue = self.sec_hz * FOOD_CUE_ONSET_SEC
            for name in ['all_ate', 'omission', 'surprise']:
                index = onsets_dict[f'{name}_index']
                n_trials = len(index)
                onsets = [onsets_dict[f'first_{name}'][:n_trials], [cue] * n_trials,
                          onsets_dict[f'reward_{name}'][:n_trials]]
                trial_types.append([index, onsets])

        return trial_types

    def analyze_day(self, day, phases, reward):
        """Per trial mean responses of every cell of one day, per trial type."""
        day_data = day.load_data_dict()
        cells = day.main_analyzer.min_max_normalization(day_data['cells'])
        trial_types = self.trial_types(day, day_data, reward)

        responses = []
        with Pool() as pool:
            for index, onsets in trial_types:
                responses.append(pool.starmap(self.select_mean_responses, [
                    (cell, index, onsets[phases[i]]) for i, cell in enumerate(cells)]))

        rewards, omissions, surprises = responses
        indexes = [trial_types[1][0], trial_types[2][0]]
        return rewards, omissions, surprises, indexes

    def save_data(self, water, food):
        """Save the responses of both days, and the omission and surprise trials used."""
        dict_responses = {}
        for reward, (rewards, omissions, surprises, indexes) in [['water', water], ['food', food]]:
            dict_responses[f'{reward}_rewards'] = rewards
            dict_responses[f'{reward}_omissions'] = omissions
            dict_responses[f'{reward}_surprises'] = surprises
            dict_responses[f'{reward}_indexes'] = indexes
        np.save(join(self.week_data, 'dict_mean_responses_per_trial.npy'), dict_responses)

    def run(self):
        """Compute the responses on both days and save them."""
        classification = np.load(join(self.week_data, 'cell_types_classification.npy'), allow_pickle=True)[()]
        water = self.analyze_day(self.days[0], classification['phases_water'], 'water')
        food = self.analyze_day(self.days[1], classification['phases_food'], 'food')
        self.save_data(water, food)
        print(f'finished {self.mouse.name}')


def main():
    """Compute the per trial responses of every mouse of the cell types experiment."""
    for mouse_dict in CELL_TYPES_MICE:
        mouse = Mouse(mouse_dict, mouse_dict[DAYS], mouse_dict[WEEK])
        DictMeanResponses(mouse).run()


if __name__ == '__main__':
    main()
