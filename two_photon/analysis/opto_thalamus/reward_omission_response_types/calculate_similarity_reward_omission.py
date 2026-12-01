"""Cells whose omission response looks like their reward response, phase by phase.

Every cell is compared between the rewarded and the omitted trials of the control part of
each day, once per phase of the trial, on the Pearson correlation of the two mean traces and
on the size of the omission response. The classification is saved next to the week data for
classify_cells.py, which groups the cells.
"""
import random
import numpy as np
import pandas as pd
from os.path import join
import matplotlib.pyplot as plt
from multiprocessing import Pool
from scipy.stats import pearsonr
from scipy.ndimage import uniform_filter1d

from core.config import *
from core.mouse import Mouse
from core.experiment_constants import ExperimentConstants

plt.rcParams['svg.fonttype'] = 'none'

MICE = OPTO_MICE
REWARDS = ('water', 'food')

PATH = join(RESULTS_PATH, 'opto_thalamus', 'cell_types', 'single_cells_classification')
VISUALIZE = True
FIXED_THRESH = 0.8

PRE_EVENT = 1  # seconds
POST_EVENT = 4  # seconds
POST_CUE = 9  # seconds from the trial start, end of the food cue window

SMOOTH = 5  # frames
ITERATIONS = 500
N_STD = 2
MIN_PEARSON = 0.5
AMP_RANGE = (0.5, 1.5)
LENGTH_PERCENTILE = 60
MIN_OMISSIONS = 3


class ClassifyRewardOmissionOpto(ExperimentConstants):
    """The reward and omission responses of one mouse, compared cell by cell and phase by phase."""

    def __init__(self, mouse, reward, fixed_thresh, visualize, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.mouse = mouse
        self.visualize = visualize
        self.days = self.mouse.days
        self.sec_hz = mouse.sec_hz
        self.reward = reward
        self.fixed_thresh = fixed_thresh
        self.week_data = mouse.week.data_dir_path
        self.single_cell_dir = join(PATH, mouse.name)
        self.main_analyzer = None  # the analyzer of the day being analysed, set by analyse_day

    def amplitude_signification(
            self, response, reward_amp_sign, reward_max, reward_max_std, reward_min, reward_min_std, amplitude_main):
        """Whether the response reaches the same size as the reward response of the same cell."""
        sig_amplitude = False

        amplitude, amp_sign = (max(response), 'max') if max(response) > abs(min(response)) else (
            min(response), 'min')
        normalized_amplitude = round(amplitude / amplitude_main, 2)

        amplitude_max = max(response)
        amplitude_min = min(response)

        if reward_amp_sign == amp_sign:
            amp_range_max = (reward_max - N_STD * reward_max_std < amplitude_max
                             < reward_max + N_STD * reward_max_std)
            amp_range_min = (reward_min - N_STD * reward_min_std < amplitude_min
                             < reward_min + N_STD * reward_min_std)
            if amp_range_max and amp_range_min and AMP_RANGE[0] < normalized_amplitude < AMP_RANGE[1]:
                sig_amplitude = True
        return sig_amplitude, normalized_amplitude

    def find_pearson_threshold(self, trials, n_trials):
        """The similarity of two disjoint halves of the rewarded trials, over many random draws."""
        all_pearson = []
        max_responses_group1 = []
        min_responses_group1 = []
        for _ in range(ITERATIONS):
            sampled = random.sample(range(len(trials)), 2 * n_trials)
            random_indexes_1 = sampled[:n_trials]
            random_indexes_2 = sampled[n_trials:]
            min_len = min([len(trials[i]) for i in [*random_indexes_1, *random_indexes_2]])
            group1 = pd.DataFrame([trials[i][:min_len] for i in random_indexes_1]).mean().values
            group2 = pd.DataFrame([trials[i][:min_len] for i in random_indexes_2]).mean().values
            all_pearson.append(pearsonr(group1, group2)[0])
            max_responses_group1.append(max(group1))
            min_responses_group1.append(min(group1))

        mean_pearson = np.mean(all_pearson)
        std_pearson = np.std(all_pearson)
        mean_amplitude_max = np.mean(max_responses_group1)
        std_amplitude_max = np.std(max_responses_group1)
        mean_amplitude_min = np.mean(min_responses_group1)
        std_amplitude_min = np.std(min_responses_group1)
        return mean_pearson, std_pearson, mean_amplitude_max, std_amplitude_max, mean_amplitude_min, std_amplitude_min

    def select_trials_per_cell_by_phase(self, cell, index, start, end, n_trials=None):
        """The mean trace of one cell over one phase of the trials of index, and its error.

        With n_trials, also the similarity threshold of the cell from find_pearson_threshold.
        """
        all_trials = self.main_analyzer.load_trials_by_index(index, cell)
        bl_sub = all_trials.sub(all_trials.iloc[:, :self.main_analyzer.frames_pre_trial].mean(axis=1), axis=0)
        rewards_responses = [bl_sub.iloc[i, start[i]:end[i]].values for i in range(len(bl_sub))]
        length = int(np.percentile([len(t[~np.isnan(t)]) for t in rewards_responses], LENGTH_PERCENTILE))
        final_reward_trials = [t[~np.isnan(t)] for t in rewards_responses]
        mean = pd.DataFrame(final_reward_trials).iloc[:, :length].mean(axis=0).values
        sem = pd.DataFrame(final_reward_trials).iloc[:, :length].std(axis=0, ddof=0).values / np.sqrt(len(index))
        if n_trials is None:
            return mean, sem
        return mean, sem, self.find_pearson_threshold(final_reward_trials, n_trials)

    def single_plot_configuration(self, response, std, color, label):
        """One trace with its error band."""
        plt.plot(response, color=color, linewidth=1.5, label=label)
        plt.fill_between(
            range(len(response)), response - std, response + std, color=color, alpha=0.1)

    def calculate_amplitude(self, main_response, omission_amp, max_amplitude, std_max_amplitude,
                            min_amplitude, std_min_amplitude):
        """The omission response against the size of the reward response of the same cell."""
        amplitude_main, main_sign = (max(main_response), 'max') if max(main_response) > abs(min(main_response)) else (
            min(main_response), 'min')

        sig_omission, norma_omission = self.amplitude_signification(
            omission_amp, main_sign, max_amplitude, std_max_amplitude, min_amplitude, std_min_amplitude, amplitude_main)

        return sig_omission, norma_omission

    def individual_cell_analysis(self, reward_response, omission_response, max_length):
        """One cell in one phase: how similar its omission response is to its reward response."""
        mean_pearson_r, std_pearson_r, max_amplitude_r, std_max_amplitude_r, min_amplitude_r, std_min_amplitude_r = \
            reward_response[2]

        pre_event = PRE_EVENT * self.sec_hz
        max_amplitude_r = max_amplitude_r - reward_response[0][:pre_event].mean()
        min_amplitude_r = min_amplitude_r - reward_response[0][:pre_event].mean()
        reward_response[0] = reward_response[0] - reward_response[0][:pre_event].mean()
        omission_response[0] = omission_response[0] - omission_response[0][:pre_event].mean()

        sig_amp_r_o, norm_amp_r_o = self.calculate_amplitude(
            reward_response[0], omission_response[0], max_amplitude_r, std_max_amplitude_r, min_amplitude_r,
            std_min_amplitude_r)

        pearson_r_o, _ = pearsonr(reward_response[0][:max_length], omission_response[0][:max_length])

        sig_pearson_r_o = (mean_pearson_r - std_pearson_r * N_STD < pearson_r_o and pearson_r_o > MIN_PEARSON
                           and mean_pearson_r > MIN_PEARSON) or pearson_r_o > self.fixed_thresh

        return sig_pearson_r_o, pearson_r_o, norm_amp_r_o, sig_amp_r_o, [reward_response, omission_response]

    def select_phases_responses(self, cells, index, onset_first, onset_reward, offset, trials_for_thresh):
        """The mean trace of every cell over every phase of the trials of index."""
        pre_event = PRE_EVENT * self.sec_hz
        post_event = POST_EVENT * self.sec_hz

        if len(offset):
            # Water phases
            onsets_first_lick = [[lick - pre_event, lick + post_event] for lick in onset_first]
            onsets_last_lick = [[lick - pre_event, lick + post_event] for lick in offset]
            onsets_rewards = [[lick - pre_event, lick + post_event] for lick in onset_reward]

            all_onsets = [onsets_first_lick, onsets_rewards, onsets_last_lick]

        else:
            # Food phases
            cue_end = self.main_analyzer.frames_pre_trial + self.main_analyzer.cue_frames
            onsets_licks = [[lick - pre_event, lick + post_event] for lick in onset_first]
            onsets_cue = [[cue_end, POST_CUE * self.sec_hz] for _ in range(len(index))]
            onsets_rewards = [[lick - pre_event, lick + post_event] for lick in onset_reward]

            all_onsets = [onsets_licks, onsets_cue, onsets_rewards]

        all_responses = []
        with Pool() as pool:
            for i_onsets, onsets in enumerate(all_onsets):
                # Phases that fall on the same window are taken from the first one of them
                if onsets in all_onsets[:i_onsets]:
                    all_responses.append(all_responses[all_onsets.index(onsets)])
                    continue
                start = [o[0] for o in onsets]
                end = [o[1] for o in onsets]
                all_responses.append(pool.starmap(self.select_trials_per_cell_by_phase,
                                                  [(cell, index, start, end, trials_for_thresh) for cell in cells]))

        return all_responses

    def calculate_pearson_classification(self, cells, reward, omission):
        """Every cell of one phase, classified by its reward response against its omission one."""
        max_len_first = min(len(reward[0][0]), len(omission[0][0]))
        with Pool() as pool:
            classification = pool.starmap(self.individual_cell_analysis, [
                (list(reward[i]), list(omission[i]), max_len_first) for i in range(len(cells))])
        return classification

    def analyze_food_by_phase(self, day, cells):
        """The three food phases of one day, rewards against omissions."""
        consumption_dict = np.load(join(self.week_data, 'food_consumption_onsets.npy'), allow_pickle=True)[()][day.name]
        opto_onsets = np.where(day.load_data_dict()['trials_classification'] == day.opto_trigger)[0]
        omission_index = [i for i in consumption_dict['omission_index'] if i < opto_onsets[0]]
        reward_index = [i for i in consumption_dict['ate_index'] if i < opto_onsets[0]]
        trials_for_thresh = len(omission_index)

        len_reward = len(reward_index)
        r_lick, r_cue, r_reward = self.select_phases_responses(
            cells, reward_index, consumption_dict['first_ate'][:len_reward],
            consumption_dict['reward_ate'][:len_reward], [], trials_for_thresh)

        len_omission = len(omission_index)
        o_lick, o_cue, o_reward = self.select_phases_responses(
            cells, omission_index, consumption_dict['first_omission'][:len_omission],
            consumption_dict['reward_omission'][:len_omission], [], None)

        classification_lick = self.calculate_pearson_classification(cells, r_lick, o_lick)
        classification_cue = self.calculate_pearson_classification(cells, r_cue, o_cue)
        classification_reward = self.calculate_pearson_classification(cells, r_reward, o_reward)

        return classification_lick, classification_cue, classification_reward

    def analyze_water_by_phase(self, day, cells):
        """The three water phases of one day, rewards against omissions."""
        licks_dict = np.load(join(self.week_data, 'water_licks_onsets.npy'), allow_pickle=True)[()][day.name]
        opto_onsets = np.where(day.load_data_dict()['trials_classification'] == day.opto_trigger)[0]

        omission_index = [i for i in licks_dict['omission_index'] if i < opto_onsets[0]]
        if len(omission_index) < MIN_OMISSIONS:
            # Too few omissions with licks, so they are taken from the trial classification. These
            # have no lick timings, and all three phases fall on the water delivery
            trials_types = self.main_analyzer.change_to_regular_opto_trials(
                day, day.load_data_dict()['trials_classification'])
            omission_index = [i for i in np.where(trials_types == day.omission_water)[0] if i < opto_onsets[0]]
            delivery_onsets = [self.main_analyzer.frames_pre_trial + self.main_analyzer.cue_frames] * len(
                omission_index)
            o_first, o_reward, o_last = self.select_phases_responses(
                cells, omission_index, delivery_onsets, delivery_onsets, delivery_onsets, None)

        else:
            relevant_omissions = [i for i, v in enumerate(licks_dict['omission_index']) if v in omission_index]
            o_first, o_reward, o_last = self.select_phases_responses(
                cells, omission_index, [licks_dict['first_omission'][i] for i in relevant_omissions],
                [licks_dict['reward_omission'][i] for i in relevant_omissions],
                [licks_dict['offset_omission'][i] for i in relevant_omissions], None)

        trials_for_thresh = len(omission_index)
        drank_index = [i for i in licks_dict['drank_index'] if i < opto_onsets[0]]
        relevant_drank = [i for i, v in enumerate(licks_dict['drank_index']) if v in drank_index]

        r_first, r_reward, r_last = self.select_phases_responses(
            cells, drank_index, [licks_dict['first_drank'][i] for i in relevant_drank],
            [licks_dict['reward_drank'][i] for i in relevant_drank],
            [licks_dict['offset_drank'][i] for i in relevant_drank], trials_for_thresh)

        classification_first = self.calculate_pearson_classification(cells, r_first, o_first)
        classification_reward = self.calculate_pearson_classification(cells, r_reward, o_reward)
        classification_last = self.calculate_pearson_classification(cells, r_last, o_last)

        return classification_first, classification_reward, classification_last

    def analyse_day(self, day):
        """The phases of one day, from its smoothed and normalized cells."""
        self.main_analyzer = day.main_analyzer
        cells = day.load_data_dict()['cells']
        normalized_cells = self.main_analyzer.min_max_normalization(cells)
        smoothed_cells = [[uniform_filter1d(trial, SMOOTH) for trial in cell] for cell in normalized_cells]
        if self.reward == 'water':
            return self.analyze_water_by_phase(day, smoothed_cells)
        else:
            return self.analyze_food_by_phase(day, smoothed_cells)

    def subplot_configuration(self, reward, omission):
        """The reward and the omission trace of one phase, one over the other."""
        self.single_plot_configuration(reward[0], reward[1], 'red', 'Rewards')
        self.single_plot_configuration(omission[0], omission[1], 'blue', 'Omissions')
        plt.axvline(x=PRE_EVENT * self.sec_hz, linewidth=1, color='black', linestyle='--')
        plt.legend()

    def visualize_individual_cell(self, first_1, last_cue_1, reward_1, first_2, last_cue_2, reward_2,
                                  first_3, last_cue_3, reward_3, cell_i):
        """One figure per cell, a subplot per phase and day."""
        plt.figure(figsize=[24, 18])
        plt.suptitle(f'cell {cell_i}')

        if self.reward == 'water':
            titles = np.hstack([[f'first water {i}', f'reward water {i}', f'last water {i}'] for i in range(1, 4)])
        else:
            titles = np.hstack([[f'food lick {i}', f'food cue {i}', f'food reward {i}'] for i in range(1, 4)])

        for i, v in enumerate(
                [first_1, last_cue_1, reward_1, first_2, last_cue_2, reward_2, first_3, last_cue_3, reward_3]):
            plt.subplot(3, 3, i + 1)
            sig_pearson, pearson, amplitude, sig_amplitude, all_activity = v
            reward, omission = all_activity
            plt.title(f'{titles[i]}\n pearson: {round(pearson, 2)}, {sig_pearson}, amp: {amplitude}, {sig_amplitude}')
            self.subplot_configuration(reward, omission)

        plt.subplots_adjust(hspace=0.5, wspace=0.7)
        plt.savefig(join(self.single_cell_dir, f'{cell_i}.jpg'))
        plt.close()

    def save_data(self, day1, day2, day3):
        """Save the classification of every phase and day next to the week data."""
        if self.reward == 'water':
            titles_responses = ['first_water', 'reward_water', 'last_water']
        else:
            titles_responses = ['lick_food', 'cue_food', 'reward_food']

        dict_classification = {}
        for i_day, day in enumerate([day1, day2, day3]):
            day_dict = {}
            for name, values in zip(titles_responses, day):
                day_dict[name] = {
                    'sig_pearson': [values[i][0] for i in range(len(values))],
                    'pearson': [values[i][1] for i in range(len(values))],
                    'amplitude': [values[i][2] for i in range(len(values))],
                    'sig_amplitude': [values[i][3] for i in range(len(values))],
                    'activity': [values[i][4] for i in range(len(values))]}

            dict_classification[f'day_{i_day + 1}'] = day_dict

        np.save(join(self.week_data, 'cell_types', 'pearson_amp_classification_baseline.npy'), dict_classification)

    def run(self):
        """Classify every day of the week, leaving out second sessions of the same date."""
        relevant_days = [day for day in self.days if day.name[-1] != 'b']
        phase_a_1, phase_b_1, phase_c_1 = self.analyse_day(relevant_days[0])
        phase_a_2, phase_b_2, phase_c_2 = self.analyse_day(relevant_days[1])
        phase_a_3, phase_b_3, phase_c_3 = self.analyse_day(relevant_days[2])

        if self.visualize:
            with Pool() as pool:
                pool.starmap(self.visualize_individual_cell, [(
                    phase_a_1[i], phase_b_1[i], phase_c_1[i], phase_a_2[i], phase_b_2[i], phase_c_2[i],
                    phase_a_3[i], phase_b_3[i], phase_c_3[i], i) for i in range(len(phase_a_1))])

        self.save_data(
            [phase_a_1, phase_b_1, phase_c_1], [phase_a_2, phase_b_2, phase_c_2], [phase_a_3, phase_b_3, phase_c_3])
        print(f'finished data processing {self.mouse.name}')


def main():
    """Classify the cells of every mouse of the optogenetic inhibition experiments, for both rewards."""
    for reward in REWARDS:
        week_type = f'opto_{reward}_week'
        days = f'opto_{reward}_days'
        for mouse_dict in MICE:
            # YP84 has no omission trials in the water week
            if reward == 'water' and mouse_dict == MOUSE_YP84:
                continue
            if week_type in mouse_dict.keys():
                mouse = Mouse(mouse_dict, mouse_dict[days], mouse_dict[week_type])
                ClassifyRewardOmissionOpto(mouse, reward, FIXED_THRESH, VISUALIZE).run()


if __name__ == '__main__':
    main()
