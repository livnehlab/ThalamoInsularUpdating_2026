"""Analysis steps shared by the single cells scripts: the trial windows and the cell groups."""
import numpy as np
from os.path import join
from scipy import stats

from core.experiment_constants import ExperimentConstants

GROUP_NAMES = ['no change', 'stronger', 'weaker', 'opposite sign']
GROUP_COLORS = ['gray', 'crimson', 'steelblue', 'darkorange']
DICT_RESPONSES_TYPES = {
    'no_change': 0,
    'stronger': 1,
    'weaker': 2,
    'opposite_sign': 3,
}

# 'short' is the trials right after the first opto pulse, 'long' the trials after the last one
EFFECT_TYPES = ['short', 'long']
N_TRIALS = 10  # trials taken from every window, the same amount for both effects and both rewards

# A cell counts as changed only when the end falls outside [0.9, 1.1] of the start, and the
# two differ by at least the absolute delta. Min and max keep the band right for a negative start
NEGLIGIBLE_RATIO = 0.1
NO_CHANGE_RATIO_LOW = 0.9
NO_CHANGE_RATIO_HIGH = 1.1
NO_CHANGE_MIN_ABS_DELTA = 0.025

# A cell is responsive when its mean response in the early or the late trials of a control
# day differs from zero. Only responsive cells are classified
RESPONSIVE_P_THRESHOLD = 0.05
RESPONSIVE_WINDOW_TRIALS = 40
RESPONSIVE_LATE_START = 310
RESPONSIVE_LATE_END = 350


def compute_responsive_one_day(day_responses):
    """The cells whose response differs from zero in the early or the late trials of one day."""
    responsive = np.zeros(len(day_responses), dtype=bool)
    if len(day_responses[0]) > RESPONSIVE_LATE_END:
        late_slice = slice(RESPONSIVE_LATE_START, RESPONSIVE_LATE_END)
    else:
        late_slice = slice(-RESPONSIVE_WINDOW_TRIALS, None)

    for i, cell in enumerate(day_responses):
        cell = np.asarray(cell)
        for window in [cell[:RESPONSIVE_WINDOW_TRIALS], cell[late_slice]]:
            if len(window) >= 2 and np.std(window) > 0:
                _, p = stats.ttest_1samp(window, popmean=0)
                if p < RESPONSIVE_P_THRESHOLD:
                    responsive[i] = True
                    break

    return responsive


def assign_group(s_mean, e_mean):
    """The group of one cell: stronger, weaker or opposite sign."""
    abs_s = abs(s_mean)
    abs_e = abs(e_mean)

    start_negligible = (abs_s < NEGLIGIBLE_RATIO * abs_e) if abs_e != 0 else False
    end_negligible = (abs_e < NEGLIGIBLE_RATIO * abs_s) if abs_s != 0 else False

    if start_negligible:
        return DICT_RESPONSES_TYPES['stronger']
    if end_negligible:
        return DICT_RESPONSES_TYPES['weaker']
    if s_mean * e_mean < 0:
        return DICT_RESPONSES_TYPES['opposite_sign']

    return DICT_RESPONSES_TYPES['stronger'] if abs_e > abs_s else DICT_RESPONSES_TYPES['weaker']


def format_p(p):
    """The p value as it is written into a title."""
    if np.isnan(p):
        return 'n/a'
    if p < 0.001:
        return 'p<0.001'
    return f'p={p:.3f}'


def stars_from_p(p):
    """The significance of a p value, as stars."""
    if np.isnan(p):
        return 'n/a'
    return '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else 'ns'


class SingleCellsAnalyzer(ExperimentConstants):
    """The trials the single cells scripts measure over, for one week of one reward."""

    def __init__(self, week, reward, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.week = week
        self.reward = reward

    def load_reward_index(self, day):
        """The trials of one day the mouse consumed the reward in."""
        if self.reward == 'water':
            dict_reward = np.load(join(self.week.data_dir_path, 'water_licks_onsets.npy'),
                                  allow_pickle=True)[()][day.name]
            return dict_reward['drank_index']
        dict_reward = np.load(join(self.week.data_dir_path, 'food_consumption_onsets.npy'),
                              allow_pickle=True)[()][day.name]
        return dict_reward['ate_index']

    def load_reward_onsets(self, day):
        """The frame the mouse consumed the reward at, for every trial of one day."""
        if self.reward == 'water':
            dict_reward = np.load(join(self.week.data_dir_path, 'water_licks_onsets.npy'),
                                  allow_pickle=True)[()][day.name]
            return dict_reward['reward_drank']
        dict_reward = np.load(join(self.week.data_dir_path, 'food_consumption_onsets.npy'),
                              allow_pickle=True)[()][day.name]
        return dict_reward['reward_ate']

    def window_indices(self, day):
        """The trials of the three windows of one day, and the full index they are taken from."""
        day_cues = day.load_data_dict()['cues']
        opto_timing = np.where(day_cues == day.opto_trigger_signal)[0]
        index = self.load_reward_index(day)

        # Both effects are measured against the same trials, the ones before the light starts
        possible_start = [i for i in index if i < opto_timing[0]]
        index_start = possible_start[-N_TRIALS:]
        index_short_end = [i for i in index if i > opto_timing[0]][:N_TRIALS]

        index_end_possible = [i for i in index if i > opto_timing[-1]]
        if len(index_end_possible) > N_TRIALS:
            index_long_end = index_end_possible[:N_TRIALS]
        else:
            index_long_end = index[-N_TRIALS:]

        return index, {'start': index_start, 'short': index_short_end, 'long': index_long_end}

    def window_means(self, day, day_responses):
        """The mean response of every cell in each window of one day, from the saved responses."""
        index, windows = self.window_indices(day)
        return {name: [np.mean([cell[i] for i, trial in enumerate(index) if trial in window_index])
                       for cell in day_responses]
                for name, window_index in windows.items()}
