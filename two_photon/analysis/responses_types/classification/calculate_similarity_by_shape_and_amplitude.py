"""Compares every cell's responses to rewarded, omission and surprise trials.

For each cell of the cell types experiment, the mean responses to rewarded,
omission and surprise trials are compared pair by pair, by shape (Pearson
correlation, with the surprise response shifted by its best lag) and by
amplitude. A comparison is significant when it falls within the spread found
between two random samples of the rewarded trials, drawn THRESHOLD_ITERATIONS
times. This is done on the thirsty day,
aligned to the first lick, the last lick and the reward onset, and on the
hungry day, aligned to the first lick, the cue and the reward onset.

The result is saved to pearson_classification_final.npy in the week data
folder, which the other scripts of responses_types read. Longer responses of
the same trials, the surprise shifted by the lag found here, are saved to
cell_types_activity_2_sec_bl.npy for the heatmaps. Main script of
responses_types/classification.
"""
import numpy as np
from os.path import join
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from multiprocessing import Pool
from scipy.stats import pearsonr
from scipy.ndimage import uniform_filter1d

from core.config import *
from core.mouse import Mouse
from core.visualizer import Visualizer
from analysis.responses_types.classification.cell_types_analyzer import (CellTypesAnalyzer, SEC_BEFORE, SEC_AFTER, MAX_LAG_SEC, N_STD, MIN_AMP_RATIO,
                                 MAX_AMP_RATIO)

DAYS = 'cell_types_days'
WEEK = 'cell_types_week'

VISUALIZE = True
THRESHOLD_ITERATIONS = 500
FIXED_THRESH = 0.8
MIN_PEARSON = 0.5
N_SEM = 2
PEAK_WINDOW_SEC = 0.25
SMOOTH_FACTOR = 10

# The surprise windows are MAX_LAG_SEC longer, the largest lag searched for by
# calculate_cross_correlation, which relies on this difference.
SEC_AFTER_SURPRISE = SEC_AFTER + MAX_LAG_SEC
FOOD_CUE_START_SEC = 3  # 1 s into the cue, nothing usually happens in its first second
FOOD_CUE_END_SEC = 8
FOOD_CUE_END_SEC_SURPRISE = FOOD_CUE_END_SEC + MAX_LAG_SEC
# Longer windows, saved for the heatmaps only
LONG_SEC_BEFORE = 3
LONG_SEC_AFTER = 12
FOOD_CUE_LONG_START_SEC = 1
FOOD_CUE_LONG_END_SEC = 12
PATH = join(RESULTS_PATH, 'cell_types', 'classification', 'single_cells')


class ClassifyRewardOmissionSurprise(Visualizer):
    """Compares the rewarded, omission and surprise responses of one mouse."""

    def __init__(self, mouse):
        super().__init__(mouse.sec_hz)
        self.mouse = mouse
        self.days = self.mouse.days
        self.week_data = mouse.week.data_dir_path
        self.analyzer = CellTypesAnalyzer(self.sec_hz, THRESHOLD_ITERATIONS)

    def single_plot_configuration(self, response, std, color, label):
        """Plot one mean response with its error band."""
        plt.plot(response, color=color, linewidth=1.5, label=label)
        plt.fill_between(
            range(len(response)), response - std, response + std, color=color, alpha=0.1)

    def individual_cell_analysis(
            self, reward_response, omission_response, surprise_response, max_length, n_special_trials, do_lag):
        """Compare the three responses of one cell by shape and amplitude.

        Each response is [mean, error], and the rewarded one also carries the
        thresholds from the random samples of the rewarded trials. With do_lag
        the surprise response is first shifted to best match the other one;
        without it, all responses are baseline subtracted instead.
        """
        mean_pearson_r, std_pearson_r, max_amplitude_r, std_max_amplitude_r, min_amplitude_r, std_min_amplitude_r = \
            reward_response[2]

        # Shift surprise response
        if do_lag:
            shifted_s_o, o_s_lag_value = self.analyzer.calculate_cross_correlation(
                omission_response[0], surprise_response[0], max_length)
            shifted_s_r, lag_value = self.analyzer.calculate_cross_correlation(
                reward_response[0], surprise_response[0], max_length)
            shifted_surprise_std = self.analyzer.shift_by_lag(surprise_response[1], lag_value)[:max_length]
        else:
            # lick offset phase, no lag and baseline subtraction
            baseline = self.sec_hz * SEC_BEFORE
            shifted_s_r = surprise_response[0][:max_length] - surprise_response[0][:baseline].mean()
            shifted_s_o = surprise_response[0][:max_length] - surprise_response[0][:baseline].mean()
            shifted_surprise_std = surprise_response[1][:max_length]
            max_amplitude_r = max_amplitude_r - reward_response[0][:baseline].mean()
            min_amplitude_r = min_amplitude_r - reward_response[0][:baseline].mean()
            reward_response[0] = reward_response[0] - reward_response[0][:baseline].mean()
            omission_response[0] = omission_response[0] - omission_response[0][:baseline].mean()
            o_s_lag_value = 0
            lag_value = 0

        # Calculate amplitudes - rewards
        sig_amp_r_o, sig_amp_r_s, norm_amp_r_o, norm_amp_r_s = self.analyzer.calculate_amplitude(
            reward_response[0], omission_response[0], shifted_s_r, max_amplitude_r, std_max_amplitude_r,
            min_amplitude_r, std_min_amplitude_r)

        # Calculate amplitudes - omission-surprise
        if n_special_trials[0] > n_special_trials[1]:
            main_response = omission_response[0]
            main_sem = omission_response[1] / np.sqrt(n_special_trials[0])
            sec_response = shifted_s_o
        else:
            main_response = shifted_s_o
            main_sem = self.analyzer.shift_by_lag(
                surprise_response[1], o_s_lag_value)[:max_length] / np.sqrt(n_special_trials[1])
            sec_response = omission_response[0]

        if max(main_response) > abs(min(main_response)):
            main_amplitude, sec_amplitude = max(main_response), max(sec_response)
        else:
            main_amplitude, sec_amplitude = min(main_response), min(sec_response)

        norm_amp_o_s = round(main_amplitude / sec_amplitude, 2)
        sig_amplitude_o_s = False
        if norm_amp_o_s > 0:
            peak_window = int(self.sec_hz * PEAK_WINDOW_SEC)
            max_amp_idx = np.where(main_response == max(main_response))[0][0]
            if max_amp_idx < peak_window:
                max_amp_idx = peak_window
            min_amp_idx = np.where(main_response == min(main_response))[0][0]
            if min_amp_idx < peak_window:
                min_amp_idx = peak_window
            sem_o_s_amp_max = np.mean(main_sem[max_amp_idx - peak_window: max_amp_idx + peak_window])
            sem_o_s_amp_min = np.mean(main_sem[min_amp_idx - peak_window: min_amp_idx + peak_window])
            o_s_amp_range_max = max(main_response) - N_SEM * sem_o_s_amp_max < max(
                sec_response) < max(main_response) + N_SEM * sem_o_s_amp_max
            o_s_amp_range_min = min(main_response) - N_SEM * sem_o_s_amp_min < min(
                sec_response) < min(main_response) + N_SEM * sem_o_s_amp_min

            if o_s_amp_range_max and o_s_amp_range_min and MIN_AMP_RATIO < norm_amp_o_s < MAX_AMP_RATIO:
                sig_amplitude_o_s = True

        # Calculate Pearson correlations
        final_length_o_s = min(max_length, len(shifted_s_o))
        final_length_r_s = min(max_length, len(shifted_s_r))

        pearson_r_s, _ = pearsonr(reward_response[0][:final_length_r_s], shifted_s_r)
        pearson_r_o, _ = pearsonr(reward_response[0][:max_length], omission_response[0][:max_length])
        pearson_o_s, _ = pearsonr(omission_response[0][:final_length_o_s], shifted_s_o)

        sig_pearson_r_s = (mean_pearson_r - std_pearson_r * N_STD < pearson_r_s and pearson_r_s > MIN_PEARSON
                           and mean_pearson_r > MIN_PEARSON) or pearson_r_s > FIXED_THRESH
        sig_pearson_r_o = (mean_pearson_r - std_pearson_r * N_STD < pearson_r_o and pearson_r_o > MIN_PEARSON
                           and mean_pearson_r > MIN_PEARSON) or pearson_r_o > FIXED_THRESH
        sig_pearson_o_s = pearson_o_s > FIXED_THRESH

        return [sig_pearson_r_o, sig_pearson_r_s, sig_pearson_o_s], \
               [pearson_r_o, pearson_r_s, pearson_o_s], \
               [norm_amp_r_o, norm_amp_r_s, norm_amp_o_s], \
               [sig_amp_r_o, sig_amp_r_s, sig_amplitude_o_s], \
               [reward_response, omission_response, [shifted_s_r, shifted_surprise_std]], lag_value

    def select_phases_responses(
            self, cells, index, onset_first, onset_reward, offset, trials_for_thresh, surprise=False):
        """Mean response of every cell in each phase window of the given trials.

        Water trials (offset given) are cut around the first lick, the last lick
        and the reward onset, food trials around the first lick, the cue and the
        reward onset. Returns the short windows, used for the classification,
        and the long windows, saved for the heatmaps.
        """
        test_period = self.sec_hz * SEC_AFTER
        from_cue_period = self.sec_hz * FOOD_CUE_END_SEC
        if surprise:
            test_period = self.sec_hz * SEC_AFTER_SURPRISE
            from_cue_period = self.sec_hz * FOOD_CUE_END_SEC_SURPRISE
        before = self.sec_hz * SEC_BEFORE
        long_before = self.sec_hz * LONG_SEC_BEFORE
        long_after = self.sec_hz * LONG_SEC_AFTER

        if len(offset):
            # Water phase
            phases_onsets = [onset_first, offset, onset_reward]
            short_windows = [[[o - before, o + test_period] for o in onsets] for onsets in phases_onsets]
            long_windows = [[[max(o - long_before, 0), o + long_after] for o in onsets] for onsets in phases_onsets]

        else:
            # Food phase
            cue = [[FOOD_CUE_START_SEC * self.sec_hz, from_cue_period] for _ in range(len(index))]
            long_cue = [[FOOD_CUE_LONG_START_SEC * self.sec_hz, FOOD_CUE_LONG_END_SEC * self.sec_hz]
                        for _ in range(len(index))]
            short_windows = [[[o - before, o + test_period] for o in onset_first], cue,
                             [[o - before, o + test_period] for o in onset_reward]]
            long_windows = [[[max(o - long_before, 0), o + long_after] for o in onset_first], long_cue,
                            [[max(o - long_before, 0), o + long_after] for o in onset_reward]]

        short_responses = []
        long_responses = []
        with Pool() as pool:
            for onsets in short_windows:
                start = [o[0] for o in onsets]
                end = [o[1] for o in onsets]
                short_responses.append(pool.starmap(self.analyzer.select_trials_per_cell_by_phase,
                                                    [(cell, index, start, end, trials_for_thresh) for cell in cells]))
            for onsets in long_windows:
                start = [o[0] for o in onsets]
                end = [o[1] for o in onsets]
                long_responses.append(pool.starmap(self.analyzer.select_trials_per_cell_by_phase,
                                                   [(cell, index, start, end) for cell in cells]))

        return short_responses, long_responses

    def shift_long_responses(self, reward, omission, surprise, classifications):
        """Group the long responses by phase, the surprise shifted by each cell's lag.

        The lag of each phase is the one found for that phase in the
        classification.
        """
        long_responses = []
        for phase, classification in enumerate(classifications):
            shifted_surprise = [
                [self.analyzer.shift_by_lag(np.asarray(part), classification[cell][5]) for part in response]
                for cell, response in enumerate(surprise[phase])]
            long_responses.append([reward[phase], omission[phase], shifted_surprise])
        return long_responses

    def calculate_pearson_classification(self, cells, reward, omission, surprise, n_trials, do_lag=True):
        """Run individual_cell_analysis on every cell, in parallel."""
        max_len_first = min(len(reward[0][0]), len(omission[0][0]), len(surprise[0][0]))
        with Pool() as pool:
            classification = pool.starmap(self.individual_cell_analysis, [
                (list(reward[i]), list(omission[i]), surprise[i], max_len_first, n_trials, do_lag)
                for i in range(len(cells))])
        return classification

    def analyze_food_by_phase(self, cells):
        """Classify the cells on the hungry day, in each of its three phases."""
        consumption_dict = np.load(join(self.week_data, 'food_onsets.npy'), allow_pickle=True)[()]
        reward_index, omission_index, surprise_index = self.analyzer.select_trials(consumption_dict, ate_day=True)

        trials_for_thresh = min(len(surprise_index), len(omission_index))

        len_reward = len(reward_index)
        r_short, r_long = self.select_phases_responses(
            cells, reward_index, consumption_dict['first_all_ate'][:len_reward],
            consumption_dict['reward_all_ate'][:len_reward], [], trials_for_thresh)

        len_omission = len(omission_index)
        o_short, o_long = self.select_phases_responses(
            cells, omission_index, consumption_dict['first_omission'][:len_omission],
            consumption_dict['reward_omission'][:len_omission], [], [])

        len_surprise = len(surprise_index)
        s_short, s_long = self.select_phases_responses(
            cells, surprise_index, consumption_dict['first_surprise'][:len_surprise],
            consumption_dict['reward_surprise'][:len_surprise], [], [], surprise=True)

        r_lick, r_cue, r_reward = r_short
        o_lick, o_cue, o_reward = o_short
        s_lick, s_cue, s_reward = s_short
        special_idx = (len(omission_index), len(surprise_index))
        classification_lick = self.calculate_pearson_classification(cells, r_lick, o_lick, s_lick, special_idx)
        classification_cue = self.calculate_pearson_classification(cells, r_cue, o_cue, s_cue, special_idx)
        classification_reward = self.calculate_pearson_classification(cells, r_reward, o_reward, s_reward, special_idx)

        long_responses = self.shift_long_responses(
            r_long, o_long, s_long, [classification_lick, classification_cue, classification_reward])

        return classification_lick, classification_cue, classification_reward, long_responses

    def analyze_water_by_phase(self, cells):
        """Classify the cells on the thirsty day, in each of its three phases."""
        licks_dict = np.load(join(self.week_data, 'licks_onsets.npy'), allow_pickle=True)[()]
        reward_index, omission_index, surprise_index = self.analyzer.select_trials(licks_dict)

        trials_for_thresh = min(len(surprise_index), len(omission_index))

        len_reward = len(reward_index)
        r_short, r_long = self.select_phases_responses(
            cells, reward_index, licks_dict['first_drank'][:len_reward], licks_dict['reward_drank'][:len_reward],
            licks_dict['offset_drank'][:len_reward], trials_for_thresh)

        len_omission = len(omission_index)
        o_short, o_long = self.select_phases_responses(
            cells, omission_index, licks_dict['first_omission'][:len_omission],
            licks_dict['reward_omission'][:len_omission], licks_dict['offset_omission'][:len_omission], [])

        len_surprise = len(surprise_index)
        s_short, s_long = self.select_phases_responses(
            cells, surprise_index, licks_dict['first_surprise'][:len_surprise],
            licks_dict['reward_surprise'][:len_surprise], licks_dict['offset_surprise'][:len_surprise], [],
            surprise=True)

        r_first, r_last, r_reward = r_short
        o_first, o_last, o_reward = o_short
        s_first, s_last, s_reward = s_short
        special_idx = (len(omission_index), len(surprise_index))
        classification_first = self.calculate_pearson_classification(cells, r_first, o_first, s_first, special_idx)
        classification_last = self.calculate_pearson_classification(
            cells, r_last, o_last, s_last, special_idx, do_lag=False)
        classification_reward = self.calculate_pearson_classification(cells, r_reward, o_reward, s_reward, special_idx)

        long_responses = self.shift_long_responses(
            r_long, o_long, s_long, [classification_first, classification_last, classification_reward])

        return classification_first, classification_last, classification_reward, long_responses

    def analyse_day(self, day, ate_day=False):
        """Normalize and smooth the cells of one day, then classify them."""
        cells = day.load_data_dict()['cells']
        normalized_cells = day.main_analyzer.min_max_normalization(cells)
        smoothed_cells = [[uniform_filter1d(trial, SMOOTH_FACTOR) for trial in cell] for cell in normalized_cells]
        if not ate_day:
            return self.analyze_water_by_phase(smoothed_cells)
        else:
            return self.analyze_food_by_phase(smoothed_cells)

    def subplot_configuration(self, reward, omission, surprise, title):
        """Plot the three responses of one phase, with the onset marked."""
        self.single_plot_configuration(reward[0], reward[1], 'red', 'Rewards')
        self.single_plot_configuration(omission[0], omission[1], 'blue', 'Omissions')
        self.single_plot_configuration(surprise[0], surprise[1], 'green', 'Surprises')
        onset = self.sec_hz * SEC_BEFORE
        plt.axvline(x=onset, linewidth=1, color='black', linestyle='--')
        self.set_xticks(len(reward[0]), x_lines=[onset], intervals=self.sec_hz)
        plt.legend()
        plt.title(title)

    @staticmethod
    def title_configurations(main_title, pearson, sig_pearson, amplitude, sig_amplitude, lag):
        """Title of one phase: the Pearson correlations, amplitudes and lag."""
        return f'{main_title}\n ' \
               f'R-O: {round(pearson[0], 2)}, {sig_pearson[0]}, ' \
               f'R-S: {round(pearson[1], 2)}, {sig_pearson[1]}, ' \
               f'O-S: {round(pearson[2], 2)}, {sig_pearson[2]},\n ' \
               f'amp: {amplitude[0]}, {sig_amplitude[0]}, ' \
               f'amp: {amplitude[1]}, {sig_amplitude[1]}, ' \
               f'amp: {amplitude[2]}, {sig_amplitude[2]}\n' \
               f' Lag: {lag},'

    def visualize_individual_cell(
            self, first_water, last_water, reward_water, food_lick, food_cue, food_reward, cell_i):
        """Save one figure per cell, one panel per phase."""
        plt.figure(figsize=[24, 18])
        plt.suptitle(f'cell {cell_i}')

        names = ['first water', 'last water', 'reward water', 'food lick', 'food cue', 'food reward']
        for i, v in enumerate([first_water, last_water, reward_water, food_lick, food_cue, food_reward]):
            plt.subplot(2, 3, i + 1)
            sig_pearson, pearson, amplitude, sig_amplitude, all_activity, lag_water1 = v
            reward, omission, surprise = all_activity

            title = self.title_configurations(names[i], pearson, sig_pearson, amplitude, sig_amplitude, lag_water1)
            self.subplot_configuration(reward, omission, surprise, title)

        plt.subplots_adjust(hspace=0.5, wspace=0.7)
        plt.savefig(join(PATH, f'{self.mouse.name}_cell_{cell_i}.jpg'))
        plt.close()

    def save_data(
            self, first_water, last_water, reward_water, long_water, food_lick, food_cue, food_reward, long_food):
        """Save the classification of every phase, and the long responses for the heatmaps."""
        dict_classification = {'order': 'reward-omission, reward-surprise, omission-surprise'}
        dict_long = {}

        for name, values in [['first_water', first_water],
                             ['last_water', last_water],
                             ['reward_water', reward_water],
                             ['food_lick', food_lick],
                             ['food_cue', food_cue],
                             ['food_reward', food_reward],
                             ]:
            dict_classification[name] = {
                'sig_pearson': [values[i][0] for i in range(len(values))],
                'pearson': [values[i][1] for i in range(len(values))],
                'amplitude': [values[i][2] for i in range(len(values))],
                'sig_amplitude': [values[i][3] for i in range(len(values))],
                'activity': [values[i][4] for i in range(len(values))],
                'lag': [values[i][5] for i in range(len(values))]}

        for names, long_responses in [[['first_water', 'last_water', 'reward_water'], long_water],
                                      [['food_lick', 'food_cue', 'food_reward'], long_food]]:
            for name, phase_responses in zip(names, long_responses):
                dict_long[name] = phase_responses

        np.save(join(self.week_data, 'pearson_classification_final.npy'), dict_classification)
        np.save(join(self.week_data, 'cell_types_activity_2_sec_bl.npy'), dict_long)

    def run(self):
        """Classify the cells on both days, plot them if asked, and save."""
        first_water, last_water, reward_water, long_water = self.analyse_day(self.days[0])
        food_lick, food_cue, food_reward, long_food = self.analyse_day(self.days[1], ate_day=True)

        if VISUALIZE:
            with Pool() as pool:
                pool.starmap(self.visualize_individual_cell, [(
                    first_water[i], last_water[i], reward_water[i],
                    food_lick[i], food_cue[i], food_reward[i], i) for i in range(len(first_water))])

        self.save_data(
            first_water, last_water, reward_water, long_water, food_lick, food_cue, food_reward, long_food)

        print(f'finished {self.mouse.name}')


def main():
    """Classify the cells of every mouse of the cell types experiment."""
    for mouse_dict in CELL_TYPES_MICE:
        mouse = Mouse(mouse_dict, mouse_dict[DAYS], mouse_dict[WEEK])
        ClassifyRewardOmissionSurprise(mouse).run()


if __name__ == '__main__':
    main()
