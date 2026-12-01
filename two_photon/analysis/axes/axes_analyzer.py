"""Shared helpers for the axes scripts.

An axis is the direction in population activity from the start to the end of a
session (for a food day split into a and b: from the start of a to the start of
b), taken from the ITIs of clean neutral trials (no licking at their end).
AxesAnalyzer selects those trials, cuts their ITIs, builds the axes, and
projects ITI activity onto them. Used by every script in axes/ and its
subfolders.
"""
import warnings

import numpy as np
import pandas as pd

from core.experiment_constants import ExperimentConstants
from core.main_analyzer import MainAnalyzer
from core.run import Run

ITI_SEC = 3  # the ITI is the last 3 s of each trial
LICK_FREE_ITIS = 2  # a neutral trial is clean if there are no licks in its last 2 ITIs (6 s)
MAX_NO_CONSUMPTION = 5  # the session is over at the first 5 reward trials in a row without consumption
START_FRACTION = 0.2  # the start of the axis: neutral trials before the first 20% of rewards ...
MAX_START_REWARDS = 30  # ... or before the 30th reward, whichever comes first
MAX_WATER_REWARDS = {'YP79': 150}  # on water days, only the first N rewards of these mice count
MIN_AXIS_TRIALS = 5  # warn when the start or the end of an axis has fewer neutral trials than this


class AxesAnalyzer(ExperimentConstants):
    """Trial selection, ITI extraction, axes and projections for one frame rate."""

    def __init__(self, sec_hz, *args, **kwargs):
        ExperimentConstants.__init__(self, *args, **kwargs)
        self.sec_hz = sec_hz
        self.main_analyzer = MainAnalyzer(sec_hz)

    @property
    def iti_slice(self):
        """Length of one ITI, in frames."""
        return ITI_SEC * self.sec_hz

    def find_last_reward(self, classification, cues, day):
        """Return the trial where the mouse is taken to stop consuming, and the indices of all consumed rewards.

        With both rewards in the session, it is the last consumed reward. With one
        reward, it is the last consumed reward before the first MAX_NO_CONSUMPTION
        reward trials in a row without consumption, or the last consumed reward if
        there is no such run. For the mice in MAX_WATER_REWARDS, only their first
        rewards count on water days.
        """
        classification = np.array(classification)
        if day.pellet_signal in cues and day.fluid_signal in cues:
            all_rewards_trials = np.where(
                (classification == day.ate) | (classification == day.omission_food_taste) | (classification == day.drank))[0]
            return all_rewards_trials[-1], all_rewards_trials
        else:
            if day.pellet_signal in cues:
                trials_for_consumption_index = np.where(
                    (classification == day.ate) | (classification == day.omission_food_taste) | (
                            classification == day.problem))[0]
                all_rewards_trials = np.where(
                    (classification == day.ate) | (classification == day.omission_food_taste))[0]
                all_cues = np.where(np.array(cues) == day.pellet_signal)[0]
            else:
                trials_for_consumption_index = np.where((classification == day.drank) | (classification == day.problem))[0]
                all_rewards_trials = np.where(classification == day.drank)[0]
                all_cues = np.where(np.array(cues) == day.fluid_signal)[0]
                if day.mouse_name in MAX_WATER_REWARDS and day.drank in classification:
                    trials_for_consumption_index = trials_for_consumption_index[:MAX_WATER_REWARDS[day.mouse_name]]
                    all_rewards_trials = all_rewards_trials[:MAX_WATER_REWARDS[day.mouse_name]]
            consumption_index = [True if i in trials_for_consumption_index else False for i in all_cues]
            last_reward = all_rewards_trials[-1]
            for i in range(len(consumption_index) - MAX_NO_CONSUMPTION):
                if consumption_index[i:i + MAX_NO_CONSUMPTION] == [False] * MAX_NO_CONSUMPTION:
                    last_reward = all_cues[i]
                    if all_cues[i] not in all_rewards_trials:
                        last_reward = [t for t in all_rewards_trials if t < all_cues[i]][-1]
                    break
            return last_reward, all_rewards_trials

    def find_relevant_neutral_index(self, day, classification, licks_water, licks_food):
        """Return the neutral trials with no water or pellet licks in their last LICK_FREE_ITIS ITIs.

        Pellet licks are ignored when any run of the day is flagged with constant
        pellet licks.
        """
        ignore_pellet_licks = sum([Run(path, self.sec_hz).constant_pellet_licks for path in day.runs_paths])
        neutral_index = np.where(classification == day.neutral)[0]

        good_neutral_trials_index = []
        for i in neutral_index:
            try:
                water_licks = licks_water[i][-self.iti_slice * LICK_FREE_ITIS:]
            except IndexError:
                water_licks = [0]
            food_licks = [0]
            if not ignore_pellet_licks:
                try:
                    food_licks = licks_food[i][-self.iti_slice * LICK_FREE_ITIS:]
                except IndexError:
                    pass
            if sum(water_licks) == 0 and sum(food_licks) == 0:
                good_neutral_trials_index.append(i)

        return good_neutral_trials_index

    def find_start_limit(self, classification, cues, day):
        """Return the trial that ends the start of the axis.

        The START_FRACTION-th reward, or the MAX_START_REWARDS-th reward, whichever
        comes first. Rewards are the consumed rewards of find_last_reward, plus the
        problem trials on a pellet cue: those pellets were mostly eaten, only the
        detection failed. Problem trials on a water or a neutral cue are not
        counted.
        """
        classification = np.array(classification)
        cues = np.array(cues)[:len(classification)]
        _, consumed = self.find_last_reward(classification, cues, day)
        problem_food = np.where((classification == day.problem) & (cues == day.pellet_signal))[0]
        rewards = np.sort(np.concatenate([consumed, problem_food])).astype(int)
        try:
            return min(rewards[int(len(rewards) * START_FRACTION)], rewards[MAX_START_REWARDS])
        except IndexError:
            # Fewer rewards than MAX_START_REWARDS.
            return rewards[int(len(rewards) * START_FRACTION)]

    def find_trials_for_axes(self, day, cues, classification, good_neutral_trials_index):
        """Return the neutral trials for the start and for the end of the axis of a single-session day.

        Start: before the first START_FRACTION of rewards, or the MAX_START_REWARDS-th
        reward, whichever comes first (see find_start_limit). End: the same number
        of trials, the last ones before the mouse stops consuming.
        """
        last_reward, _ = self.find_last_reward(classification, cues, day)
        limit_reward_start_index = self.find_start_limit(classification, cues, day)
        start_index = [i for i in good_neutral_trials_index if i < limit_reward_start_index]
        end_index = [i for i in good_neutral_trials_index if i < last_reward][-len(start_index):]
        if len(start_index) < MIN_AXIS_TRIALS:
            warnings.warn(f'{day.name}: only {len(start_index)} neutral trials per axis edge')
        print(f'{day.name}: start {len(start_index)} trials (before trial {limit_reward_start_index}), '
              f'end {len(end_index)} trials (before the last reward, trial {last_reward})')
        return start_index, end_index

    def select_iti(self, cell_data, relevant_trials_index):
        """Concatenate the ITIs of the given trials for one cell."""
        iti_ends = []
        for trial in relevant_trials_index:
            iti_ends.extend(cell_data[trial][-self.iti_slice:])
        return np.array(iti_ends)

    def cut_iti(self, cells_data, index, do_mean=False):
        """Concatenated ITIs of the given trials for every cell, or their mean per cell if do_mean."""
        cells_iti = [self.select_iti(cells_data[cell], index) for cell in range(len(cells_data))]
        if do_mean:
            return np.array([cell.mean() for cell in cells_iti])
        else:
            return cells_iti

    def create_dot_product_iti(self, cells_iti_df, vector):
        """Project ITI activity onto an axis, scaled so the start of the axis is 1 and the end is 0."""
        start_vector = vector['start']
        end_vector = vector['end']
        sub_start_finish = vector['sub']
        dot_products = cells_iti_df.T @ sub_start_finish
        normalized_dot_products = (dot_products - end_vector) / (start_vector - end_vector)
        return normalized_dot_products

    def find_axes(self, day):
        """Return the mean start and end population activity of a single-session day, and its last axis trial."""
        day_data = day.load_data_dict()
        day_cues = day_data['cues']
        day_trials = day_data['trials_classification'][:-1]
        if day.is_light:
            day_cues = self.main_analyzer.change_to_regular_opto_cues(day, day_cues)
            day_trials = self.main_analyzer.change_to_regular_opto_trials(day, day_trials)

        relevant_trials_index = self.find_relevant_neutral_index(
            day, day_trials, day_data['water_licks'], day_data['pellet_licks'])
        start_index, end_index = self.find_trials_for_axes(day, day_cues, day_trials, relevant_trials_index)

        fix_cells_baseline = self.main_analyzer.rearrange_cells_without_baseline(day_data['cells'])
        day_cells_data = self.main_analyzer.min_max_normalization(fix_cells_baseline)
        start_iti = self.cut_iti(day_cells_data, start_index, do_mean=True)
        end_iti = self.cut_iti(day_cells_data, end_index, do_mean=True)

        return start_iti, end_iti, end_index[-1]

    def find_iti_df(self, day):
        """Return the ITIs of the clean neutral trials of a day (cells x frames), their indices, and all trial types."""
        day_data = day.load_data_dict()
        day_trials = day_data['trials_classification'][:-1]
        if day.is_light:
            day_trials = self.main_analyzer.change_to_regular_opto_trials(day, day_trials)

        relevant_trials_index = self.find_relevant_neutral_index(
            day, day_trials, day_data['water_licks'], day_data['pellet_licks'])

        fix_cells_baseline = self.main_analyzer.rearrange_cells_without_baseline(day_data['cells'])
        day_cells_data = self.main_analyzer.min_max_normalization(fix_cells_baseline)
        cells_iti = self.cut_iti(day_cells_data, relevant_trials_index)

        return pd.DataFrame(cells_iti), relevant_trials_index, day_trials

    def load_session(self, day):
        """Cues, trial types, clean neutral trials and normalized cells of one session, as in find_iti_df."""
        day_data = day.load_data_dict()
        cues = day_data['cues'][:-1]
        trials = day_data['trials_classification'][:-1]
        if day.is_light:
            cues = self.main_analyzer.change_to_regular_opto_cues(day, cues)
            trials = self.main_analyzer.change_to_regular_opto_trials(day, trials)
        neutral_index = self.find_relevant_neutral_index(day, trials, day_data['water_licks'], day_data['pellet_licks'])
        cells = self.main_analyzer.min_max_normalization(
            self.main_analyzer.rearrange_cells_without_baseline(day_data['cells']))
        return cues, trials, neutral_index, cells

    def find_axes_food(self, days):
        """Return the mean start and end population activity of a food day split into sessions a and b.

        Start: the clean neutral trials of session a (hungry) before the first
        START_FRACTION of its rewards, or its MAX_START_REWARDS-th reward, whichever
        comes first, with problem trials counted as rewards (see find_start_limit).
        This is the same rule as for water.

        End: the first clean neutral trials of session b, as many as the start,
        whether or not the mouse is still eating. The mouse starts session b
        already satiated but still engaged in the task, so the start of b captures
        satiety without the disengagement that comes at the end of a session.

        Each session is processed exactly as in find_iti_df, so the axis lives in
        the same space as the projected ITIs. The last axis trial returned is from
        session a: the last clean neutral trial before the mouse stops eating in a.
        """
        daya, dayb = days
        cues_a, trials_a, neutral_a, cells_a = self.load_session(daya)
        _, _, neutral_b, cells_b = self.load_session(dayb)

        last_reward_a, _ = self.find_last_reward(trials_a, cues_a, daya)
        limit_reward_start_index = self.find_start_limit(trials_a, cues_a, daya)
        start_index = [i for i in neutral_a if i < limit_reward_start_index]  # indices into session a
        end_index = list(neutral_b[:len(start_index)])  # indices into session b: its start
        if len(start_index) < MIN_AXIS_TRIALS:
            warnings.warn(f'{daya.name}: only {len(start_index)} neutral trials per axis edge')
        if len(end_index) < len(start_index):
            warnings.warn(f'{dayb.name}: only {len(end_index)} clean neutral trials, fewer than the '
                          f'{len(start_index)} of the start')
        print(f'{daya.name}+{dayb.name}: start {len(start_index)} trials from a (before trial '
              f'{limit_reward_start_index}), end {len(end_index)} trials from the start of b')

        start_iti = self.cut_iti(cells_a, start_index, do_mean=True)
        end_iti = self.cut_iti(cells_b, end_index, do_mean=True)

        last_index_a = [i for i in neutral_a if i < last_reward_a][-1]
        last_index_b = end_index[-1]
        return start_iti, end_iti, [last_index_a, last_index_b]

    def find_vector(self, day, food=False):
        """Return the axis of a day and its parts.

        day is one Day, or the [a, b] sessions of a food day with food=True.
        Returns the axis (end minus start), the projections of the start and the
        end on it, the start and end population activity, and the last axis trial.
        """
        if food:
            start_of_session, end_of_session, last_index = self.find_axes_food(day)
        else:
            start_of_session, end_of_session, last_index = self.find_axes(day)

        sub_start_finish = end_of_session - start_of_session
        start_vector = np.dot(start_of_session, sub_start_finish)
        end_vector = np.dot(end_of_session, sub_start_finish)

        return sub_start_finish, start_vector, end_vector, start_of_session, end_of_session, last_index

    def find_vector_dict(self, day, food=False):
        """find_vector, as the dictionary saved in 'axes_vector_neutral.npy'."""
        sub, start, end, start_population, end_population, last_index = self.find_vector(day, food)
        return {'sub': sub, 'start': start, 'end': end, 'start_population': start_population,
                'end_population': end_population, 'last_index_vector': last_index}

    def find_opto_onsets(self, day, axes_trials):
        """Return the frames, in the concatenated ITIs of axes_trials, where the light starts and ends."""
        trials_type = day.load_data_dict()['trials_classification']
        opto_onsets = np.where(trials_type == day.opto_trigger)[0]
        light_start = len([i for i in axes_trials if i < opto_onsets[0]]) * self.iti_slice
        light_end = (len([i for i in axes_trials if i < opto_onsets[-1]]) + 1) * self.iti_slice
        return light_start, light_end

    def day_length(self, day_products):
        """Number of frames of a day's projection up to its last axis trial."""
        last_trial = day_products['last_vector_trial']
        return np.where(day_products['relevant_trials'] == last_trial)[0][0] * self.iti_slice
