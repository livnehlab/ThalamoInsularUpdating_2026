"""The response of every cell on every trial of the day, in the phase that fits it best.

For each cell, the phase picked by classify_cells.py sets where in the trial its response is
measured: the mean over the first seconds after that phase's onset, on every rewarded and every
omitted trial of the day. Saved per week, with the trials they come from, for
corr_reward_omission_groups_pooled.py.
"""
import numpy as np
from os.path import join
from multiprocessing import Pool

from core.config import *
from core.mouse import Mouse
from core.experiment_constants import ExperimentConstants

MICE = OPTO_MICE
REWARDS = ('water', 'food')

RESPONSE_WINDOW = 2  # seconds, the usual consumption window after the onset


class DictPhaseResponses(ExperimentConstants):
    """The per-trial phase responses of one mouse, for every day of the week."""

    def __init__(self, mouse, reward, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.mouse = mouse
        self.days = self.mouse.days
        self.sec_hz = mouse.sec_hz
        self.reward = reward
        self.week_data = mouse.week.data_dir_path
        self.main_analyzer = None  # the analyzer of the day being analysed, set by analyze_rewards
        if reward == 'water':
            self.dict_onsets = join(self.week_data, 'water_licks_onsets.npy')
        else:
            self.dict_onsets = join(self.week_data, 'food_consumption_onsets.npy')

    def save_data(self, day1, day2, day3):
        """Save the reward and omission responses of every day, and the trials they come from."""
        dict_classification = {}
        for i_day, day in enumerate([day1, day2, day3]):
            responses_reward, responses_omission, reward_index, omission_index = day
            dict_classification[f'day{i_day + 1}_reward'] = responses_reward
            dict_classification[f'day{i_day + 1}_omission'] = responses_omission
            dict_classification[f'day{i_day + 1}_reward_index'] = reward_index
            dict_classification[f'day{i_day + 1}_omission_index'] = omission_index
        np.save(join(self.week_data, 'cell_types', 'dict_phase_responses_per_trial.npy'), dict_classification)

    def select_mean_responses(self, cell, index, start):
        """The mean response of one cell in the window after start, on every trial of index."""
        all_trials = self.main_analyzer.load_trials_by_index(index, cell)
        bl_sub = all_trials.sub(all_trials.iloc[:, :self.main_analyzer.frames_pre_trial].mean(axis=1), axis=0)
        window = RESPONSE_WINDOW * self.sec_hz
        return [bl_sub.iloc[t][start[t]: start[t] + window].mean() for t in range(len(bl_sub))]

    def analyze_rewards(self, day, index_dict, phases):
        """The responses of every cell of one day on its rewarded and omitted trials, and those trials."""
        self.main_analyzer = day.main_analyzer
        day_data = day.load_data_dict()
        cells = self.main_analyzer.min_max_normalization(day_data['cells'])
        cue_end = self.main_analyzer.frames_pre_trial + self.main_analyzer.cue_frames

        omission_index = index_dict['omission_index']

        if self.reward == 'water':
            reward_index = index_dict['drank_index']
            reward_onsets = [index_dict['first_drank'], index_dict['reward_drank'], index_dict['offset_drank']]
            omission_onsets = [index_dict['first_omission'], index_dict['reward_omission'],
                               index_dict['offset_omission']]

        else:
            reward_index = index_dict['ate_index']
            reward_onsets = [index_dict['first_ate'], [cue_end] * len(reward_index), index_dict['reward_ate']]
            omission_onsets = [index_dict['first_omission'], [cue_end] * len(omission_index),
                               index_dict['reward_omission']]

        with Pool() as pool:
            responses_reward = pool.starmap(
                self.select_mean_responses, [(cell, reward_index, reward_onsets[phases[icell]])
                                             for icell, cell in enumerate(cells)])
            responses_omissions = pool.starmap(
                self.select_mean_responses, [(cell, omission_index, omission_onsets[phases[icell]])
                                             for icell, cell in enumerate(cells)])

        return responses_reward, responses_omissions, list(reward_index), list(omission_index)

    def run(self):
        """The responses of every day of the week, leaving out second sessions of the same date."""
        dict_onsets = np.load(self.dict_onsets, allow_pickle=True)[()]
        phases = np.load(join(self.week_data, 'cell_types', 'cell_types_omission.npy'), allow_pickle=True)[()]
        days = [d for d in self.days if d.name[-1] != 'b']
        day1 = self.analyze_rewards(days[0], dict_onsets[days[0].name], phases['day_1']['best_phase'])
        day2 = self.analyze_rewards(days[1], dict_onsets[days[1].name], phases['day_2']['best_phase'])
        day3 = self.analyze_rewards(days[2], dict_onsets[days[2].name], phases['day_3']['best_phase'])
        self.save_data(day1, day2, day3)

        print(f'finished data processing {self.mouse.name}')


def main():
    """Save the phase responses of every mouse of the optogenetic inhibition experiments, for both rewards."""
    for reward in REWARDS:
        days = f'opto_{reward}_days'
        week = f'opto_{reward}_week'
        for mouse_dict in MICE:
            # YP84 has no omission trials in the water week
            if reward == 'water' and mouse_dict == MOUSE_YP84:
                continue
            if week in mouse_dict.keys():
                mouse = Mouse(mouse_dict, mouse_dict[days], mouse_dict[week])
                DictPhaseResponses(mouse, reward).run()


if __name__ == '__main__':
    main()
