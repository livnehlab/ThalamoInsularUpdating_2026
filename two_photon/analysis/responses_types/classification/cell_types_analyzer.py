"""Shared helpers of the cell types analyses.

Constants and functions used by several scripts of responses_types: which
trials to analyse, the mean response of a cell in a window of those trials,
the thresholds from random groups of rewarded trials, the lag between two
responses, the amplitude comparison, and the lick rate. Part of
responses_types/classification.
"""
import random
import numpy as np
import pandas as pd
from scipy.stats import pearsonr

from core.experiment_constants import ExperimentConstants
from core.main_analyzer import MainAnalyzer

N_TRIALS = 50
EXTRA_REWARD_TRIALS = 10
SEC_BEFORE = 1
SEC_AFTER = 4
# Largest lag searched between two responses. calculate_cross_correlation needs
# the second response to be this much longer than the first.
MAX_LAG_SEC = 2
LENGTH_PERCENTILE = 60
N_STD = 2
MIN_AMP_RATIO = 0.5
MAX_AMP_RATIO = 1.5
LICK_FRAMES = 3
LICK_BIN_SEC = 0.5


class CellTypesAnalyzer(ExperimentConstants):
    """Analysis steps shared by the cell types scripts."""

    def __init__(self, sec_hz, iterations=500):
        super().__init__(sec_hz=sec_hz)
        self.iterations = iterations

    @staticmethod
    def select_trials(onsets_dict, ate_day=False):
        """Indexes of the rewarded, omission and surprise trials to analyse.

        Omission and surprise trials are taken up to the last of the first
        N_TRIALS rewarded trials. Rewarded trials run on to EXTRA_REWARD_TRIALS
        past the last omission or surprise trial. Only trials with consumption
        count as rewarded. onsets_dict is licks_onsets.npy on the thirsty day,
        food_onsets.npy on the hungry day.
        """
        reward_key = 'all_ate_index' if ate_day else 'drank_index'
        first_rewards = onsets_dict[reward_key][:N_TRIALS]
        surprise_index = [i for i in onsets_dict['surprise_index'] if i < first_rewards[-1]]
        omission_index = [i for i in onsets_dict['omission_index'] if i < first_rewards[-1]]
        if ate_day:
            # Unlike water omissions, food omissions are hardly licked, so only the
            # surprise trials set where the rewarded trials end.
            last_special_trial = surprise_index[-1]
        else:
            last_special_trial = min(surprise_index[-1], omission_index[-1])
        reward_index = [i for i in onsets_dict[reward_key] if i < last_special_trial + EXTRA_REWARD_TRIALS]
        return reward_index, omission_index, surprise_index

    @staticmethod
    def shift_by_lag(array, lag):
        """Shift a response earlier by lag frames (lag is 0 or negative), dropping the frames rolled over."""
        if lag:
            shifted_array = np.roll(array, lag)[:lag]
            return shifted_array[~np.isnan(shifted_array)]
        else:
            return array

    def select_trials_per_cell_by_phase(self, cell, index, start, end, n_trials=None):
        """Mean and SEM of one cell over the given trials, each cut from start to end.

        The trials are baseline subtracted and cut to the length reached by
        LENGTH_PERCENTILE of them. With n_trials, the thresholds from random
        groups of these trials are returned as well.
        """
        all_trials = MainAnalyzer.load_trials_by_index(index, cell)
        bl_sub = all_trials.sub(all_trials.iloc[:, :self.sec_hz * self.sec_pre_trial].mean(axis=1), axis=0)
        rewards_responses = [bl_sub.iloc[i, start[i]:end[i]].values for i in range(len(bl_sub))]
        length = int(np.percentile([len(t[~np.isnan(t)]) for t in rewards_responses], LENGTH_PERCENTILE))
        final_reward_trials = [t[~np.isnan(t)] for t in rewards_responses]
        if n_trials:
            thresh_cell = self.find_pearson_threshold(final_reward_trials, n_trials)
            return pd.DataFrame(final_reward_trials).iloc[:, :length].mean(axis=0).values, \
                pd.DataFrame(final_reward_trials).iloc[:, :length].std(axis=0, ddof=0).values / np.sqrt(len(index)), thresh_cell
        else:
            return pd.DataFrame(final_reward_trials).iloc[:, :length].mean(axis=0).values, \
                pd.DataFrame(final_reward_trials).iloc[:, :length].std(axis=0, ddof=0).values / np.sqrt(len(index))

    def find_pearson_threshold(self, trials, n_trials):
        """How alike two random groups of n_trials trials are, over self.iterations draws.

        Returns the mean and SD of their Pearson correlation, and of the
        maximum and minimum of the first group's mean response.
        """
        mean_similarity = []
        max_responses_group1 = []
        min_responses_group1 = []
        for _ in range(self.iterations):
            # Two groups with no trial in common
            indexes = random.sample(range(len(trials)), 2 * n_trials)
            random_indexes_1 = indexes[:n_trials]
            random_indexes_2 = indexes[n_trials:]
            min_len = min([len(trials[i]) for i in [*random_indexes_1, *random_indexes_2]])
            group1 = pd.DataFrame([trials[i][:min_len] for i in random_indexes_1]).mean().values
            group2 = pd.DataFrame([trials[i][:min_len] for i in random_indexes_2]).mean().values
            similarity = pearsonr(group1, group2)[0]
            mean_similarity.append(similarity)
            max_responses_group1.append(max(group1))
            min_responses_group1.append(min(group1))

        mean_pearson = np.mean(mean_similarity)
        std_pearson = np.std(mean_similarity)
        mean_amplitude_max = np.mean(max_responses_group1)
        std_amplitude_max = np.std(max_responses_group1)
        mean_amplitude_min = np.mean(min_responses_group1)
        std_amplitude_min = np.std(min_responses_group1)
        return mean_pearson, std_pearson, mean_amplitude_max, std_amplitude_max, mean_amplitude_min, std_amplitude_min

    def calculate_cross_correlation(self, array1, array2, max_length):
        """Shift array2 earlier to best match array1, by up to MAX_LAG_SEC.

        The lags are read off the full cross-correlation assuming array2 is
        MAX_LAG_SEC longer than array1; with equal lengths the lag found would
        be wrong. Returns the shifted array2, cut to max_length, and the lag in
        frames (0 or negative).
        """
        max_lag = int(MAX_LAG_SEC * self.sec_hz)
        cross_corr = np.correlate(array1, array2, mode='full')
        relevant_cross_corr = cross_corr[len(array1):len(array1) + max_lag]
        lags = np.arange(-(max_lag - 1), 1, 1)
        max_corr_index = np.argmax(relevant_cross_corr)
        lag_at_max_corr = lags[max_corr_index]

        if lag_at_max_corr:
            shifted_signal2 = np.roll(array2, lag_at_max_corr)[:lag_at_max_corr]
            shifted_signal2 = shifted_signal2[~np.isnan(shifted_signal2)]
        else:
            shifted_signal2 = array2.copy()[:max_length]

        return shifted_signal2[:max_length], lag_at_max_corr

    def amplitude_signification(
            self, response, reward_amp_sign, reward_max, reward_max_std, reward_min, reward_min_std, amplitude_main):
        """Whether a response's amplitude matches the rewarded one, and its ratio to it.

        It matches when its peak has the same sign, its maximum and minimum
        fall within N_STD SD of the rewarded thresholds, and the ratio lies
        between MIN_AMP_RATIO and MAX_AMP_RATIO.
        """
        sig_amplitude = False

        amplitude, amp_sign = (max(response), 'max') if max(response) > abs(min(response)) else (
            min(response), 'min')
        normalized_amplitude = round(amplitude / amplitude_main, 2)

        amplitude_max = max(response)
        amplitude_min = min(response)

        if reward_amp_sign == amp_sign:
            amp_range_max = reward_max - N_STD * reward_max_std < amplitude_max < reward_max + N_STD * reward_max_std
            amp_range_min = reward_min - N_STD * reward_min_std < amplitude_min < reward_min + N_STD * reward_min_std
            if amp_range_max and amp_range_min and MIN_AMP_RATIO < normalized_amplitude < MAX_AMP_RATIO:
                sig_amplitude = True
        return sig_amplitude, normalized_amplitude

    def calculate_amplitude(self, main_response, omission_amp, surprise_amp, max_amplitude, std_max_amplitude,
                            min_amplitude, std_min_amplitude):
        """Compare the omission and the surprise amplitude with the rewarded one."""
        amplitude_main, main_sign = (max(main_response), 'max') if max(main_response) > abs(min(main_response)) else (
            min(main_response), 'min')

        sig_omission, norma_omission = self.amplitude_signification(
            omission_amp, main_sign, max_amplitude, std_max_amplitude, min_amplitude, std_min_amplitude, amplitude_main)
        sig_surprise, norma_surprise = self.amplitude_signification(
            surprise_amp, main_sign, max_amplitude, std_max_amplitude, min_amplitude, std_min_amplitude, amplitude_main)

        return sig_omission, sig_surprise, norma_omission, norma_surprise

    @staticmethod
    def individual_licks(trial):
        """Keep only the first frame of each lick, drawn LICK_FRAMES wide."""
        new_trial = np.zeros(len(trial), dtype=int)
        licks = np.where(np.array(trial) == 1)[0]
        first_licks = np.array([i for i in licks if i - 1 not in licks])
        all_indexes = [i for i in list(set(np.hstack([first_licks + k for k in range(LICK_FRAMES)])))
                       if i < len(new_trial)]
        new_trial[all_indexes] = 1
        return new_trial

    def calculate_lick_rate(self, lick_trials):
        """Mean and SEM across trials of the lick onsets per LICK_BIN_SEC bin.

        Each bin's value is repeated over its frames, so the result is in frames
        like the trials.
        """
        window_size = int(self.sec_hz * LICK_BIN_SEC)
        individual_licks = pd.DataFrame([self.individual_licks(trial) for trial in lick_trials])
        n_groups = individual_licks.shape[1] // window_size
        licks_per_window = individual_licks.to_numpy().reshape(
            individual_licks.shape[0], n_groups, window_size).sum(axis=2)
        mean_lick_rate = licks_per_window.mean(axis=0)
        lick_rate_expanded = np.repeat(mean_lick_rate, window_size)
        std_lick_rate = licks_per_window.std(axis=0) / np.sqrt(len(lick_trials))
        lick_rate_expanded_std = np.repeat(std_lick_rate, window_size)
        return lick_rate_expanded, lick_rate_expanded_std
