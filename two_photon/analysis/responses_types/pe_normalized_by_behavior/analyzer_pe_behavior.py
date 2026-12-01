"""Shared steps of the prediction error normalized by behaviour scripts.

Each script asks whether a prediction error cell's modulation index (MI)
between its rewarded and its prediction error response survives when the two
are compared only on trials where the mouse behaved alike. The MI is computed
twice: from all trials (original, from pearson_classification_final.npy) and
from rewarded and prediction error trials matched on one behaviour
(normalized). Everything but the behaviour and its matching rule lives here.

A script subclasses PENormalizedByBehavior, sets the day (REWARD), the
prediction error types it matches (PE_TYPES), its names and its output
folder, and defines load_behaviour, trial_measures and is_match. Its main()
calls run_mice. Part of responses_types/pe_normalized_by_behavior.
"""
import numpy as np
import pandas as pd
from os.path import join
import matplotlib.pyplot as plt
from multiprocessing import Pool
from scipy.stats import ttest_rel
from scipy.ndimage import uniform_filter1d

from core.config import *
from core.mouse import Mouse
from core.visualizer import Visualizer
from core.main_analyzer import MainAnalyzer

plt.rcParams['svg.fonttype'] = 'none'

DAYS = 'cell_types_days'
WEEK = 'cell_types_week'

PUPIL_MICE = [MOUSE_SS4, MOUSE_YP64, MOUSE_YP83, MOUSE_YP84]  # the only mice with face videos

GROUPS = ['enhanced', 'suppressed', 'specific']
SMOOTH_FACTOR = 10
RESPONSE_SEC = 5
MEASURE_SEC = 2
FOOD_CUE_ONSET_SEC = 4
MATCH_TOLERANCE = 0.1
MIN_PE_TRIALS = 3
MIN_CELLS = 7
MI_OPPOSITE_RATIO = 1.5
# Onset prefix of each phase, in the order of the phases in
# classify_into_responses_types.py. The last lick phase of the thirsty day is
# not matched, so its cells are left out.
PHASE_PREFIXES = {'water': ['first', 'reward', None], 'food': ['lick', 'cue', 'reward']}
PE_NAMES = {1: 'omission', 2: 'surprise'}


def lick_onsets(trial):
    """Frames where a lick starts, a lick being a run of consecutive lick frames."""
    ones_idx = np.where(np.array(trial) == 1)[0]
    if len(ones_idx) == 0:
        return ones_idx
    onsets = ones_idx[np.where(np.diff(ones_idx) > 1)[0] + 1]
    return np.insert(onsets, 0, ones_idx[0])


def within_tolerance(reward_value, pe_value):
    """Whether the prediction error trial's value is within MATCH_TOLERANCE of the rewarded one."""
    margin = MATCH_TOLERANCE * pe_value
    return reward_value - margin < pe_value < reward_value + margin


def match_trials(reward_values, pe_values, is_match):
    """For every prediction error trial, the rewarded trials whose behaviour matches it.

    Trials with no value (None) are skipped. Returns the matched rewarded
    trials of each kept prediction error trial, and the kept prediction error
    trials, as positions in their trial lists.
    """
    relevant_reward_trials = []
    relevant_pe_trials = []
    for i_trial, pe_value in enumerate(pe_values):
        if pe_value is None:
            continue
        relevant_reward = [i for i, v in enumerate(reward_values) if v is not None and is_match(v, pe_value)]
        if len(relevant_reward) > 0:
            relevant_reward_trials.append(relevant_reward)
            relevant_pe_trials.append(i_trial)
    return relevant_reward_trials, relevant_pe_trials


def find_relevant_pe(cells_pe_relevance, only_surprise=False, only_omission=False):
    """1 for cells with an omission prediction error, 2 for surprise, None otherwise.

    A cell with both counts as omission unless only_surprise is set.
    """
    relevant_pe = []
    for cell in cells_pe_relevance:
        if cell is None:
            relevant_pe.append(None)
        elif cell[0] == 1 and not only_surprise:
            relevant_pe.append(1)
        elif cell[1] == 1 and not only_omission:
            relevant_pe.append(2)
        else:
            relevant_pe.append(None)
    return relevant_pe


def calculate_mi(cells_reward, cells_pe):
    """MI (pe - reward) / (pe + reward) of every cell, None where it cannot be computed.

    When the two responses have opposite signs, the smaller one is taken as 0
    if the other is at least MI_OPPOSITE_RATIO times bigger; otherwise the cell
    gets None.
    """
    cells_mi = []
    for cell in range(len(cells_reward)):
        reward = cells_reward[cell]
        pe = cells_pe[cell]
        if reward is None or pe is None:
            cells_mi.append(None)
            continue
        if reward * pe < 0:
            if abs(reward / pe) >= MI_OPPOSITE_RATIO:
                pe = 0
            elif abs(pe / reward) >= MI_OPPOSITE_RATIO:
                reward = 0
            if reward != 0 and pe != 0:
                cells_mi.append(None)
                continue
        cells_mi.append((pe - reward) / (pe + reward))
    return cells_mi


def select_cell_response(reward, pe, specific):
    """The peaks of the rewarded and the prediction error response compared by the MI.

    The sign of the peak is set by the rewarded response, or by the prediction
    error response for specific cells.
    """
    main_response = pe if specific else reward
    if abs(max(main_response)) > abs(min(main_response)):
        return max(reward), max(pe)
    if specific and min(reward) < 0 and min(pe) < 0:
        return abs(min(reward)), abs(min(pe))
    return min(reward), min(pe)


def filter_pair(pair):
    """Keep the cells with both an original and a normalized MI."""
    valid_idx = [i for i in range(len(pair[0])) if pair[0][i] is not None and pair[1][i] is not None]
    return [[pair[0][i] for i in valid_idx], [pair[1][i] for i in valid_idx]]


class PENormalizedByBehavior(Visualizer):
    """Original and behaviour normalized MI of the prediction error cells of one mouse.

    Subclasses set REWARD ('water' or 'food'), PE_TYPES (the prediction error
    trial types matched), NAME and FILE_NAME (for titles and files) and PATH,
    and define load_behaviour, trial_measures and is_match.
    """
    REWARD = 'water'
    PE_TYPES = ['omission', 'surprise']
    NAME = ''
    FILE_NAME = ''
    PATH = ''

    def __init__(self, mouse):
        super().__init__(mouse.sec_hz)
        self.mouse = mouse
        self.day = mouse.days[0] if self.REWARD == 'water' else mouse.days[1]
        self.week_data = mouse.week.data_dir_path

    def load_behaviour(self):
        """The behaviour of every trial of the day."""
        raise NotImplementedError

    def trial_measures(self, behaviour, index, onsets):
        """The behaviour value of each trial in index, None where there is none."""
        raise NotImplementedError

    def is_match(self, reward_value, pe_value):
        """Whether a rewarded trial matches a prediction error trial."""
        raise NotImplementedError

    def trial_indexes(self, onsets_dict):
        """The rewarded trial type, its trials, and the omission and surprise trials."""
        reward_type = 'drank' if self.REWARD == 'water' else 'all_ate'
        pe_indexes = {'omission': onsets_dict['omission_index'], 'surprise': onsets_dict['surprise_index']}
        return reward_type, onsets_dict[f'{reward_type}_index'], pe_indexes

    def phase_onsets(self, onsets_dict, prefix, trial_type, n_trials):
        """The onsets of one phase in every trial of one type."""
        if prefix == 'cue':
            return [self.sec_hz * FOOD_CUE_ONSET_SEC] * n_trials
        key = 'first' if prefix == 'lick' else prefix
        return onsets_dict[f'{key}_{trial_type}']

    def find_matching(self, onsets_dict):
        """For every phase and prediction error type, the rewarded and prediction error trials that match."""
        behaviour = self.load_behaviour()
        reward_type, reward_index, pe_indexes = self.trial_indexes(onsets_dict)
        dict_matching = {}
        for prefix in PHASE_PREFIXES[self.REWARD]:
            if prefix is None:
                continue
            for pe in self.PE_TYPES:
                reward_values = self.trial_measures(
                    behaviour, reward_index, self.phase_onsets(onsets_dict, prefix, reward_type, len(reward_index)))
                pe_values = self.trial_measures(
                    behaviour, pe_indexes[pe], self.phase_onsets(onsets_dict, prefix, pe, len(pe_indexes[pe])))
                dict_matching[f'{prefix}_{pe}'] = match_trials(reward_values, pe_values, self.is_match)
        return dict_matching

    def load_cells_group(self, cells_group):
        """Normalized and smoothed trials of the given cells."""
        cells = self.day.load_data_dict()['cells']
        normalized_cells = [self.day.main_analyzer.min_max_single_cell(cells[i]) for i in cells_group]
        return [[uniform_filter1d(trial, SMOOTH_FACTOR) for trial in cell] for cell in normalized_cells]

    def select_mean_responses(self, cell, index, onsets, lag):
        """Baseline subtracted response of every trial, RESPONSE_SEC from its onset.

        With a lag, each trial is first shifted by it, as in the classification.
        """
        all_trials = MainAnalyzer.load_trials_by_index(index, cell)
        bl_sub = all_trials.sub(all_trials.iloc[:, :self.sec_hz * self.sec_pre_trial].mean(axis=1), axis=0)
        window = RESPONSE_SEC * self.sec_hz
        if lag:
            shifted_responses = []
            for t in range(len(bl_sub)):
                trial = bl_sub.iloc[t][onsets[t]:].values
                shifted_array = np.roll(trial, lag)[:lag]
                shifted_responses.append(shifted_array[~np.isnan(shifted_array)][:window])
            return shifted_responses
        return [bl_sub.iloc[t][onsets[t]: onsets[t] + window].values for t in range(len(bl_sub))]

    def select_matching_responses(self, dict_matching, cells_pe_type, pe_responses, reward_responses, specific):
        """Peaks of each cell's mean response over its matched rewarded and prediction error trials.

        A cell with fewer than MIN_PE_TRIALS matched prediction error trials
        gets None.
        """
        cells_reward = []
        cells_pe = []
        for cell in range(len(pe_responses)):
            cell_reward_trials, cell_pe_trials = dict_matching[cells_pe_type[cell]]
            if len(cell_pe_trials) < MIN_PE_TRIALS:
                cells_pe.append(None)
                cells_reward.append(None)
                continue
            mean_pe_responses = pd.DataFrame([pe_responses[cell][i] for i in cell_pe_trials]).mean(axis=0).values

            reward_response_trials_groups = []
            for trials_group in cell_reward_trials:
                reward_response_trials_groups.append(
                    pd.DataFrame([reward_responses[cell][i] for i in trials_group]).mean(axis=0).values)
            mean_reward_response = pd.DataFrame(reward_response_trials_groups).mean(axis=0).values

            reward, pe = select_cell_response(mean_reward_response, mean_pe_responses, specific)
            cells_reward.append(reward)
            cells_pe.append(pe)
        return cells_reward, cells_pe

    def load_original_responses(self, cells_phases):
        """Each cell's mean responses and lag in its best phase, from the classification."""
        full_classification = np.load(
            join(self.week_data, 'pearson_classification_final.npy'), allow_pickle=True)[()]
        phases_names = ['first_water', 'reward_water', 'last_water'] if self.REWARD == 'water' \
            else ['food_lick', 'food_cue', 'food_reward']
        full_activity = []
        lags = []
        for cell in range(len(cells_phases)):
            phase_name = phases_names[cells_phases[cell]]
            full_activity.append([t[0] for t in full_classification[phase_name]['activity'][cell]])
            lags.append(full_classification[phase_name]['lag'][cell])
        return full_activity, lags

    def original_mi(self, original_activity, cells_group, relevant_pe, specific):
        """MI of every cell from its responses over all trials."""
        reward_responses = []
        pe_responses = []
        for cell in cells_group:
            cell_pe = original_activity[cell][relevant_pe[cell]]
            reward, pe = select_cell_response(original_activity[cell][0], cell_pe, specific)
            reward_responses.append(reward)
            pe_responses.append(pe)
        return calculate_mi(reward_responses, pe_responses)

    def group_mi(self, cells_group, onsets_dict, cells_phases, relevant_pe, dict_matching, original_activity, lags,
                 specific):
        """Original and normalized MI of one group's cells, their medians, and the share of cells normalized.

        The medians are None when fewer than MIN_CELLS cells have both an original and a normalized MI.
        """
        reward_type, reward_index, pe_indexes = self.trial_indexes(onsets_dict)
        cells_pe_type, cells_pe_index, cells_reward_onset, cells_pe_onset = [], [], [], []
        for cell in cells_group:
            pe = PE_NAMES[relevant_pe[cell]]
            prefix = PHASE_PREFIXES[self.REWARD][cells_phases[cell]]
            cells_pe_type.append(f'{prefix}_{pe}')
            cells_pe_index.append(pe_indexes[pe])
            cells_reward_onset.append(self.phase_onsets(onsets_dict, prefix, reward_type, len(reward_index)))
            cells_pe_onset.append(self.phase_onsets(onsets_dict, prefix, pe, len(pe_indexes[pe])))

        cells = self.load_cells_group(cells_group)
        with Pool() as pool:
            reward_responses = pool.starmap(self.select_mean_responses, [
                (cell, reward_index, cells_reward_onset[i], None) for i, cell in enumerate(cells)])
            pe_responses = pool.starmap(self.select_mean_responses, [
                (cell, cells_pe_index[i], cells_pe_onset[i], lags[cells_group[i]]) for i, cell in enumerate(cells)])

        final_reward, final_pe = self.select_matching_responses(
            dict_matching, cells_pe_type, pe_responses, reward_responses, specific)
        cells_normalized = calculate_mi(final_reward, final_pe)
        cells_original = self.original_mi(original_activity, cells_group, relevant_pe, specific)
        filtered_pair = filter_pair([cells_original, cells_normalized])
        perc_cells = len([i for i in cells_normalized if i is not None]) / len(cells_original)

        if len(filtered_pair[0]) < MIN_CELLS:
            final_responses = [None, None]
        else:
            final_responses = [np.median(g) for g in filtered_pair]
        return filtered_pair, final_responses, perc_cells

    def visualize(self, correlation_pairs, percents):
        """Original against normalized MI of every cell, one panel per group."""
        titles = [f'{group.capitalize()} {round(percents[i], 2)}' for i, group in enumerate(GROUPS)]
        plt.figure(figsize=(24, 18))
        plt.suptitle(f'{self.mouse.name} rewards-pe matching {self.NAME}', size=25)
        for i in range(len(titles)):
            plt.subplot(1, 3, i + 1)
            self.plot_scatter(correlation_pairs[i], ['Original', 'Normalized'], titles[i])
        plt.savefig(join(self.PATH, f'{self.mouse.name}_pe_matched_{self.FILE_NAME}.jpg'))
        plt.close()

    def run(self):
        """MI of every group of the mouse; plots them and returns each group's medians and number of cells."""
        types_dict = np.load(join(self.week_data, 'cell_types_classification.npy'), allow_pickle=True)[()]
        relevant_pe = find_relevant_pe(types_dict[f'{self.REWARD}_pe'], only_surprise=self.PE_TYPES == ['surprise'],
                                       only_omission=self.PE_TYPES == ['omission'])
        onsets_file = 'licks_onsets.npy' if self.REWARD == 'water' else 'food_onsets.npy'
        onsets_dict = np.load(join(self.week_data, onsets_file), allow_pickle=True)[()]
        dict_matching = self.find_matching(onsets_dict)
        cells_phases = types_dict[f'phases_{self.REWARD}']
        original_activity, lags = self.load_original_responses(cells_phases)
        final_lag = [lags[i] if relevant_pe[i] == 2 else None for i in range(len(relevant_pe))]

        results = []
        for group in GROUPS:
            cells_group = [i for i in types_dict[f'{self.REWARD}_{group}_prediction_errors']
                           if relevant_pe[i] is not None and PHASE_PREFIXES[self.REWARD][cells_phases[i]] is not None]
            results.append(self.group_mi(cells_group, onsets_dict, cells_phases, relevant_pe, dict_matching,
                                         original_activity, final_lag, group == 'specific'))

        self.visualize([r[0] for r in results], [r[2] for r in results])
        return [(r[1], len(r[0][0])) for r in results]


def summary_mi_responses(groups_results, title, save_path):
    """Original against normalized median MI across mice, one panel per group, paired t-test."""
    x_labels = ['original', 'normalized']

    plt.figure(figsize=(30, 21))
    plt.suptitle(title)

    for i_r, r in enumerate(groups_results):
        # each element of r is ((median_original, median_normalized), n_cells) for one mouse
        valid = [(m[0][0], m[0][1], m[1]) for m in r
                 if m[0][0] is not None and m[0][1] is not None
                 and not np.isnan(m[0][0]) and not np.isnan(m[0][1])]

        original = [v[0] for v in valid]
        normalized = [v[1] for v in valid]
        n_cells_per_mouse = [v[2] for v in valid]

        n_mice = len(valid)
        cells_mean = np.mean(n_cells_per_mouse) if n_cells_per_mouse else 0
        cells_std = np.std(n_cells_per_mouse) if len(n_cells_per_mouse) > 1 else 0

        ttest = ttest_rel(original, normalized)

        means = [np.mean(original), np.mean(normalized)]
        sems = [np.std(original) / np.sqrt(len(original)),
                np.std(normalized) / np.sqrt(len(normalized))]

        plt.subplot(1, 3, i_r + 1)
        plt.title(
            f'{GROUPS[i_r].capitalize()}: p={round(ttest[1], 3)}\n'
            f'{n_mice} mice | {round(cells_mean, 1)}±{round(cells_std, 1)} cells/mouse',
            fontsize=24)
        plt.bar(x_labels, means, yerr=sems, capsize=10, error_kw={'elinewidth': 2, 'capthick': 2})
        for i in range(len(original)):
            plt.plot(x_labels, [original[i], normalized[i]], c='gray', alpha=0.3)
        plt.ylim(-1.1, 1.1)

    plt.savefig(f'{save_path}.jpg')
    plt.savefig(f'{save_path}.svg')
    plt.close()


def run_mice(script_class, mice):
    """Run one script on every mouse and plot the summary across mice."""
    groups_results = [[] for _ in GROUPS]
    for mouse_dict in mice:
        mouse = Mouse(mouse_dict, mouse_dict[DAYS], mouse_dict[WEEK])
        for i, result in enumerate(script_class(mouse).run()):
            groups_results[i].append(result)
        print(f'finished {mouse.name}')
    summary_mi_responses(groups_results, f'Summary MI PE normalized {script_class.NAME}',
                         join(script_class.PATH, f'summary_matching_pe_mi_{script_class.FILE_NAME}'))
