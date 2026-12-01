"""Finds which cells respond in rewarded, omission and surprise trials.

For every cell of the cell types experiment, on the thirsty and the hungry day,
the activity after the reward onset and, separately, after the cue is
compared with the baseline before the cue, trial by trial. A cell responds to
a trial type if either comparison is significant. The result is saved to
significant_cells_responses.npy in the week data folder and read by
classify_into_responses_types.py. Part of responses_types/classification.
"""
import numpy as np
import pandas as pd
from os.path import join
from multiprocessing import Pool
from scipy.stats import ttest_rel
from statsmodels.stats.multitest import multipletests
from scipy.ndimage import uniform_filter1d

from core.config import *
from core.mouse import Mouse
from core.experiment_constants import ExperimentConstants
from analysis.responses_types.classification.cell_types_analyzer import CellTypesAnalyzer

DAYS = 'cell_types_days'
WEEK = 'cell_types_week'

AVERAGE_FRAMES = 3
# Tested first on the whole window. Only if that fails are the sliding windows
# tested, with correction for the number of windows.
WHOLE_WINDOW_P = 0.1
WINDOW_FRAMES = 10
STEP_FRAMES = 3
N_CONSECUTIVE = 3
MIN_WINDOW_TRIALS = 3
SEC_AFTER_OFFSET = 5
CUE_START_SEC = 3
CUE_END_SEC = 8


class SignificantResponses(ExperimentConstants):
    """Finds the responsive cells of one mouse, per day and trial type."""

    def __init__(self, mouse):
        super().__init__(sec_hz=mouse.sec_hz)
        self.mouse = mouse
        self.days = mouse.days
        self.week_data = mouse.week.data_dir_path

    def single_cell_significance(self, cell, onsets, offsets):
        """Whether one cell's activity between onsets and offsets differs from baseline.

        First the mean of the whole window is tested against the baseline. If
        that fails, sliding windows are tested, Holm corrected, and the cell
        responds if N_CONSECUTIVE windows in a row are significant.
        """
        relevant_responses = [cell.iloc[i][onsets[i]: offsets[i]].values for i in range(len(onsets))]
        min_length = int(np.percentile([len(r) for r in relevant_responses], 60))
        df_responses = pd.DataFrame(relevant_responses).iloc[:, :min_length]
        bl = cell.iloc[:, :self.sec_hz * self.sec_pre_trial].mean(axis=1)

        if ttest_rel(bl, df_responses.mean(axis=1))[1] < WHOLE_WINDOW_P:
            return True

        p_values = []
        for frame in range(0, len(df_responses.iloc[0]) - WINDOW_FRAMES, STEP_FRAMES):
            window_activity = df_responses.iloc[:, frame: frame + WINDOW_FRAMES].mean(axis=1)
            if window_activity.count() > MIN_WINDOW_TRIALS or not window_activity.isna().sum():
                _, p_val = ttest_rel(bl, window_activity, nan_policy='omit')
                p_values.append(p_val)

        rejected = multipletests(p_values, method='holm')[0]
        binary_str = ''.join(map(str, rejected))
        return 'True' * N_CONSECUTIVE in binary_str

    def find_significant_cells(self, responses, onsets, offsets):
        """Whether each cell responds after the reward onset or after the cue."""
        with Pool() as pool:
            significance_reward = pool.starmap(
                self.single_cell_significance, [(cell, onsets, offsets) for cell in responses])
            cue_onsets = [CUE_START_SEC * self.sec_hz] * len(onsets)
            cue_offsets = [CUE_END_SEC * self.sec_hz] * len(onsets)
            significance_cue = pool.starmap(
                self.single_cell_significance, [(cell, cue_onsets, cue_offsets) for cell in responses])
        combined_significance = [a or b for a, b in zip(significance_reward, significance_cue)]
        return combined_significance

    def analyse_day(self, day, ate_day=False):
        """Find the responsive cells of one day, per trial type.

        The window runs from the reward onset to SEC_AFTER_OFFSET after the last
        lick on the thirsty day, and after the reward onset on the hungry day,
        which has no lick offset.
        """
        cells = day.load_data_dict()['cells']
        normalized_cells = day.main_analyzer.min_max_normalization(cells)
        smoothed_cells = [[uniform_filter1d(trial, AVERAGE_FRAMES) for trial in cell] for cell in normalized_cells]
        after = self.sec_hz * SEC_AFTER_OFFSET
        if not ate_day:
            licks_dict = np.load(join(self.week_data, 'licks_onsets.npy'), allow_pickle=True)[()]
            reward_index, omission_index, surprise_index = CellTypesAnalyzer.select_trials(licks_dict)
            reward_onsets = licks_dict['reward_drank'][:len(reward_index)]
            reward_offsets = [o + after for o in licks_dict['offset_drank'][:len(reward_index)]]
            omission_onsets = licks_dict['reward_omission'][:len(omission_index)]
            omission_offsets = [o + after for o in licks_dict['offset_omission'][:len(omission_index)]]
            surprise_onsets = licks_dict['reward_surprise'][:len(surprise_index)]
            surprise_offsets = [o + after for o in licks_dict['offset_surprise'][:len(surprise_index)]]

        else:
            consumption_dict = np.load(join(self.week_data, 'food_onsets.npy'), allow_pickle=True)[()]
            reward_index, omission_index, surprise_index = CellTypesAnalyzer.select_trials(
                consumption_dict, ate_day=True)
            reward_onsets = consumption_dict['reward_all_ate'][:len(reward_index)]
            reward_offsets = [o + after for o in reward_onsets]
            omission_onsets = consumption_dict['reward_omission'][:len(omission_index)]
            omission_offsets = [o + after for o in omission_onsets]
            surprise_onsets = consumption_dict['reward_surprise'][:len(surprise_index)]
            surprise_offsets = [o + after for o in surprise_onsets]

        with Pool() as pool:
            surprise_responses = pool.starmap(day.main_analyzer.load_trials_by_index, [
                (surprise_index, cell) for cell in smoothed_cells])
            omission_responses = pool.starmap(day.main_analyzer.load_trials_by_index, [
                (omission_index, cell) for cell in smoothed_cells])
            reward_responses = pool.starmap(day.main_analyzer.load_trials_by_index, [
                (reward_index, cell) for cell in smoothed_cells])

        rewards = self.find_significant_cells(reward_responses, reward_onsets, reward_offsets)
        omissions = self.find_significant_cells(omission_responses, omission_onsets, omission_offsets)
        surprises = self.find_significant_cells(surprise_responses, surprise_onsets, surprise_offsets)

        return rewards, omissions, surprises

    def save_data(self, water, food):
        """Save which cells respond, per day and trial type."""
        dict_classification = {
            'water_rewards': water[0],
            'water_omissions': water[1],
            'water_surprises': water[2],
            'food_rewards': food[0],
            'food_omissions': food[1],
            'food_surprises': food[2],
            }
        np.save(join(self.week_data, 'significant_cells_responses.npy'), dict_classification)

    def run(self):
        """Find the responsive cells on both days and save them."""
        water_responses = self.analyse_day(self.days[0])
        food_responses = self.analyse_day(self.days[1], ate_day=True)
        self.save_data(water_responses, food_responses)
        print(f'finished {self.mouse.name}')


def main():
    """Find the responsive cells of every mouse of the cell types experiment."""
    for mouse_dict in CELL_TYPES_MICE:
        mouse = Mouse(mouse_dict, mouse_dict[DAYS], mouse_dict[WEEK])
        SignificantResponses(mouse).run()


if __name__ == '__main__':
    main()
