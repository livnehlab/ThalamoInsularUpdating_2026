import numpy as np
import pandas as pd
from os.path import join
from itertools import combinations
import matplotlib.pyplot as plt
from scipy import stats
from scipy.ndimage import uniform_filter1d
from statsmodels.stats.multitest import multipletests
import math
plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['svg.fonttype'] = 'none'

from core.configurations import *
from core.mouse import Mouse
from core.processor import Processor

# Day order used when PROCESSING each mouse's days (analyze_day is called
# in this order): day 0, then day 3, then day 1, then day 2.
ANALYZE_DAYS_ORDER = [0, 3, 1, 2]

# Day order used when VISUALIZING - indexes into the per-mouse data list,
# which is built in ANALYZE_DAYS_ORDER order above.
VISUALIZE_DAYS_ORDER = [0, 2, 3, 1]

RED = "\033[31m"
RESET = "\033[0m"

PEAK_DENOMINATOR = 1.5
SAVE_PATH = join(FIGURES_PATH, 'reward_omission_surprise')

class RewardOmissionSurprise(Processor):

    def __init__(self, mouse, *args, **kwargs):
        Processor.__init__(self, *args, **kwargs)
        self.mouse = mouse
        self.days = mouse.days

    def bl_sub(self, photometry_by_trials):
        """Subtract each trial's own pre-cue (first 2s) baseline mean."""
        photometry_by_trials = pd.DataFrame(photometry_by_trials)
        baseline_vec = np.mean(photometry_by_trials.iloc[:, :self.sec_hz * 2], axis=1)
        normalized_photometry_by_trials = photometry_by_trials.sub(baseline_vec, axis=0)
        return normalized_photometry_by_trials

    def collect_trials(self, data, trials_type, cond):
        """Return just the trials classified as `cond`, trimmed to columns
        where at least one of them has real (non-NaN) data."""
        if type(data) is list:
            data = pd.DataFrame(data)
        index = np.where(np.asarray(trials_type) == cond)[0]
        trials = data.iloc[index]
        trials = trials.dropna(axis=1, how='all')
        return trials

    def bridge_peaks(self, data, start_ind, end_ind, day, condition, surprise_mean_response, surprise_check):
        """Per-trial reward-aligned peak values within [start_ind, end_ind]
        (frame_area window found earlier from the day's surprise trials).
        For 'neutral' trials, flips sign if the mean response is negative
        (so peaks are always measured as a positive deflection) and returns
        just the peaks. For other conditions, also returns the mean/std
        response, needed by bridge_peaks_omissions for that condition.
        If surprise_check, prints a warning when the surprise response isn't
        clearly bigger than this (regular) response.
        """
        data_bridge_alignment = data.iloc[:, self.sec_hz * 4:]
        relevant_data_frames = data_bridge_alignment.iloc[:, start_ind:end_ind]
        relevant_data_mean_vec = relevant_data_frames.mean(skipna=True)
        mean_response = np.mean(relevant_data_mean_vec)
        std_response = np.std(relevant_data_mean_vec)
        if condition == 'neutral' and mean_response < 0:
            data_bridge_alignment = (-1) * data_bridge_alignment
        reward_peaks_vec = self.peak_area_duration(data_bridge_alignment, 0, end_ind)
        if condition == 'neutral' and mean_response < 0:
            reward_peaks_vec = [-1 * value for value in reward_peaks_vec]
        if surprise_check == 1:
            if surprise_mean_response < (mean_response + (1.65 * std_response)):
                print(f"{RED}Surprise not different from regular reward in mouse {self.mouse.name} day {day} - {condition} {RESET}")
        if condition == 'neutral':
            return reward_peaks_vec
        else:
            return reward_peaks_vec, mean_response, std_response

    def bridge_peaks_surprise(self, data):
        """Like bridge_peaks, but for a day's surprise trials specifically:
        also determines (and returns) the [start_ind, end_ind] response
        window itself, which regular/omission trials on this day then reuse."""
        data_bridge_alignment = data.iloc[:, self.sec_hz * 4:]
        data_mean_vec = data_bridge_alignment.mean(skipna=True)
        data_mean_vec = pd.DataFrame(data_mean_vec)
        reward_peaks_vec, start_ind, end_ind = self.peak_area_duration_surprise(
            data_mean_vec, data_bridge_alignment, 0, 0, self.sec_hz, 0)
        relevant_data_frames = data_bridge_alignment.iloc[:, start_ind:end_ind]
        relevant_data_mean_vec = relevant_data_frames.mean(skipna=True)
        mean_response = np.mean(relevant_data_mean_vec)

        return reward_peaks_vec, start_ind, end_ind, mean_response

    def peak_area_duration_surprise(self, data_mean_vec, data_reward_alignment, first_value_frame, start_ind_to_check,
                                    final_hz, reward_check):
        """Find the response window [start_ind, end_ind] around the group-mean
        peak (from where the signal first exceeds a threshold near the peak,
        to where it drops back below it), then compute each trial's own peak
        value, averaged over +/-0.5s around that trial's peak frame. """
        reward_peaks_vec = []
        start_for_baseline = 0 if start_ind_to_check == 0 else start_ind_to_check - 5
        if reward_check == 0:
            data_mean_vec_new1 = data_mean_vec - np.mean(
                data_mean_vec.iloc[start_for_baseline:start_for_baseline + 5, 0])
        else:
            data_mean_vec_new1 = data_mean_vec
        data_mean_vec_new = uniform_filter1d(data_mean_vec_new1, size=10)
        peak = np.max(data_mean_vec_new[start_ind_to_check:])
        response_size = peak / PEAK_DENOMINATOR
        peak_frame = np.where(np.array(data_mean_vec_new) == peak)[0][0]
        under_response_size_frames = np.where(np.array(data_mean_vec_new) < response_size)[0]
        if len(np.where(np.array(under_response_size_frames) < peak_frame)[0]) == 0:
            start_ind = first_value_frame
        else:
            start_ind = under_response_size_frames[np.where(np.array(under_response_size_frames) < peak_frame)[0][-1]]
        if len(np.where(np.array(under_response_size_frames) > peak_frame)[0]) == 0:
            end_ind = len(data_mean_vec_new)
        else:
            end_ind = under_response_size_frames[np.where(np.array(under_response_size_frames) > peak_frame)[0][0]]
        for j in range(len(data_reward_alignment)):
            current_data_reward_alignment_new1 = data_reward_alignment.iloc[j, :] - np.mean(
                data_reward_alignment.iloc[j, start_for_baseline:start_for_baseline + 5])
            current_data_reward_alignment_new = uniform_filter1d(current_data_reward_alignment_new1, size=10)
            current_peak = np.nanmax(current_data_reward_alignment_new[start_ind_to_check:])
            if not math.isnan(current_peak):
                current_peak_frame = np.where(np.array(current_data_reward_alignment_new) == current_peak)[0][0]
                if current_peak_frame < (final_hz * 0.5):
                    start_ind_to_average = 0
                else:
                    start_ind_to_average = current_peak_frame - int(math.floor(final_hz * 0.5))
                current_around_peak = np.nanmean(current_data_reward_alignment_new[
                                                 start_ind_to_average:current_peak_frame + int(
                                                     math.floor(final_hz * 0.5))])
                reward_peaks_vec.append(current_around_peak)

        return reward_peaks_vec, start_ind, end_ind

    def peak_area_duration(self, data_reward_alignment, start_ind_to_check, end_ind_to_check):
        """Per-trial peak value (baseline-subtracted, smoothed) within
        [start_ind_to_check, start_ind_to_check+end_ind_to_check], averaged
        over +/-0.5s around each trial's own peak frame."""
        reward_peaks_vec = []
        start_for_baseline = 0 if start_ind_to_check == 0 else start_ind_to_check - 5
        for j in range(len(data_reward_alignment)):
            current_data_reward_alignment_new1 = data_reward_alignment.iloc[j, :] - np.mean(
                data_reward_alignment.iloc[j, start_for_baseline:start_for_baseline + 5])
            current_data_reward_alignment_new = uniform_filter1d(current_data_reward_alignment_new1, size=10)
            current_peak = np.nanmax(
                current_data_reward_alignment_new[start_ind_to_check:start_ind_to_check + end_ind_to_check])
            if not math.isnan(current_peak):
                current_peak_frame = np.where(np.array(current_data_reward_alignment_new) == current_peak)[0][0]
                if current_peak_frame < (self.sec_hz * 0.5):
                    start_ind_to_average = 0
                else:
                    start_ind_to_average = current_peak_frame - int(math.floor(self.sec_hz * 0.5))
                current_around_peak = np.nanmean(current_data_reward_alignment_new[
                                                 start_ind_to_average:current_peak_frame + int(
                                                     math.floor(self.sec_hz * 0.5))])
                reward_peaks_vec.append(current_around_peak)
        return reward_peaks_vec

    def bridge_peaks_omissions(self, data, start_ind, end_ind, mean_response_reward, std_response_reward, day, condition):
        """Per-trial omission-response peaks. Flips sign if the omission
        response is a clear dip (more negative than the regular reward's
        mean minus 1.65*std) or, failing that, if it's simply negative -
        so peaks are always measured as a positive deflection either way."""
        data_bridge_alignment = data.iloc[:, self.sec_hz * 4:]
        relevant_data_frames = data_bridge_alignment.iloc[:, start_ind:end_ind]
        relevant_data_mean_vec = relevant_data_frames.mean(skipna=True)
        mean_response = np.mean(relevant_data_mean_vec)
        if mean_response < (mean_response_reward - (1.65 * std_response_reward)):
            data_bridge_alignment = (-1) * data_bridge_alignment
            reward_peaks = self.peak_area_duration(data_bridge_alignment, 0, end_ind)
            reward_peaks = [-1 * value for value in reward_peaks]
        else:
            print(f"{RED}Omission not different from regular reward in mouse {self.mouse.name} day {day} - {condition} {RESET}")
            if mean_response < 0:
                data_bridge_alignment = (-1) * data_bridge_alignment
            reward_peaks = self.peak_area_duration(data_bridge_alignment, 0, end_ind)
            if mean_response < 0:
                reward_peaks = [-1 * value for value in reward_peaks]

        return reward_peaks

    def compute_reward_side(self, reward_trials, omission_trials, start_ind, end_ind,
                            day_name, surprise_mean_response, surprise_check, reward_type):
        """Reward peaks + omission peaks for one side (water or food):
        shared by the 'pure' day (with surprise stats) and the 'both sides'
        days (without)"""
        reward_peaks, mean_response_reward, std_response_reward = self.bridge_peaks(
            reward_trials, start_ind, end_ind, day_name, reward_type, surprise_mean_response, surprise_check)
        omission_reward_peaks = self.bridge_peaks_omissions(
            omission_trials, start_ind, end_ind, mean_response_reward, std_response_reward, day_name, reward_type)
        return reward_peaks, omission_reward_peaks

    def analyze_day(self, day, day_i, water_start_ind, water_end_ind, food_start_ind, food_end_ind):
        """Compute this day's reward-aligned dopamine peaks for every trial type
        visualize() actually plots: drank, water omission, water surprise, ate,
        food omission, food surprise, neutral, plus the day's highest signal
        value (used to normalize across mice in get_data()).

        Which side (water/food) gets real values vs. an empty placeholder
        depends on day_i: day_i==0 is the water day (also computes water's
        surprise stats), day_i==3 is the food day (also computes food's
        surprise stats), day_i in {1,2} computes both sides without surprise
        stats. neutral is computed on every day, using whichever side's
        start/end indices are relevant for that day.
        """

        day_data = day.load_data_dict()
        trials_type = list(day_data['classification'])
        data_trials = self.bl_sub(day_data['data_trials'])

        # Highest baseline-subtracted photometry signal of the day (used to normalize
        # across mice downstream, in get_data())
        highest_value = np.max(data_trials.max())

        # collect trials by type
        neutral_trials = self.collect_trials(data_trials, trials_type, self.neutral)
        drank_trials, water_omission_trials, water_surprise_trials = [
            self.collect_trials(data_trials, trials_type, signal) for signal in
            [self.drank, self.omission_water, self.surprise_fluid_drank]]
        ate_trials, food_omission_trials, food_surprise_trials = [
            self.collect_trials(data_trials, trials_type, signal) for signal in
            [self.ate, self.omission_pellet, self.surprise_pellet_ate]]

        water_surprise_reward_peaks, food_surprise_reward_peaks = [], []
        drank_reward_peaks, water_omission_reward_peaks = [], []
        ate_reward_peaks, food_omission_reward_peaks = [], []

        # Water side: real values on every day except day_i==3 (pure food day).
        # day_i==0 additionally computes water's surprise stats.
        if day_i != 3:
            surprise_check = 0
            water_surprise_mean_response = []
            if day_i == 0:
                if len(water_surprise_trials) > 0:
                    (water_surprise_reward_peaks, water_start_ind, water_end_ind,
                     water_surprise_mean_response) = self.bridge_peaks_surprise(water_surprise_trials)
                    surprise_check = 1
                else:
                    # No surprise trials (e.g. YP75): take the window from drank trials,
                    # surprise peaks stay empty (-> NaN in the bar plot)
                    _, water_start_ind, water_end_ind, _ = self.bridge_peaks_surprise(drank_trials)
            drank_reward_peaks, water_omission_reward_peaks = self.compute_reward_side(
                drank_trials, water_omission_trials, water_start_ind, water_end_ind, day.name,
                water_surprise_mean_response, surprise_check, 'water')

        # Food side: real values on every day except day_i==0 (pure water day).
        # day_i==3 additionally computes food's surprise stats.
        if day_i != 0:
            surprise_check = 0
            food_surprise_mean_response = []
            if day_i == 3:
                if len(food_surprise_trials) > 0:
                    (food_surprise_reward_peaks, food_start_ind, food_end_ind,
                     food_surprise_mean_response) = self.bridge_peaks_surprise(food_surprise_trials)
                    surprise_check = 1
                else:
                    # No surprise trials (e.g. YP75): take the window from ate trials,
                    # surprise peaks stay empty (-> NaN in the bar plot)
                    _, food_start_ind, food_end_ind, _ = self.bridge_peaks_surprise(ate_trials)
            ate_reward_peaks, food_omission_reward_peaks = self.compute_reward_side(
                ate_trials, food_omission_trials, food_start_ind, food_end_ind, day.name,
                food_surprise_mean_response, surprise_check, 'food')

        # Neutral is always computed, using whichever side's start/end indices apply on this day
        start_ind_neutral, end_ind_neutral = (
            (water_start_ind, water_end_ind) if day_i in (0, 1) else (food_start_ind, food_end_ind))
        neutral_reward_peaks = self.bridge_peaks(
            neutral_trials, start_ind_neutral, end_ind_neutral, day.name, 'neutral', [], 0)

        all_day_data = {
            "water_reward_peaks": drank_reward_peaks,
            "water_surprise_reward_peaks": water_surprise_reward_peaks,
            "water_omission_reward_peaks": water_omission_reward_peaks,
            "neutral_reward_peaks": neutral_reward_peaks,
            "food_reward_peaks": ate_reward_peaks,
            "food_surprise_reward_peaks": food_surprise_reward_peaks,
            "food_omission_reward_peaks": food_omission_reward_peaks,
            "highest_value": highest_value,
        }

        return all_day_data, water_start_ind, water_end_ind, food_start_ind, food_end_ind

    def run(self):
        """Run analyze_day across this mouse's days, in ANALYZE_DAYS_ORDER,
        threading each side's response window forward from its 'pure' day
        to the days that reuse it. """
        all_mouse_data, water_end_ind, water_start_ind, food_end_ind, food_start_ind = [], [], [], [], []
        for i in range(len(self.days)):
            current_day_ind = ANALYZE_DAYS_ORDER[i]
            day = self.days[current_day_ind]
            all_day_data, water_start_ind, water_end_ind, food_start_ind, food_end_ind = self.analyze_day(
                day, current_day_ind, water_start_ind, water_end_ind, food_start_ind, food_end_ind)
            all_mouse_data.append(all_day_data)
        return all_mouse_data


def get_data(all_data, values_to_get_list, day):
    """For each mouse, pull the given values from one day and normalize each
    by that day's highest signal value. """
    mice_values = []
    for mouse in all_data:
        mouse_values = []
        for value_name in values_to_get_list:
            array = mouse[day][value_name]
            highest_value = mouse[day]['highest_value']
            mouse_values.append(np.nanmean(array) / (highest_value * 0.95))
        mice_values.append(mouse_values)

    by_conditions = [np.array([mouse[c] for mouse in mice_values], dtype=float)
                      for c in range(len(values_to_get_list))]
    mean_conditions = [np.nanmean(v) for v in by_conditions]
    sem_conditions = [np.nanstd(v) / np.sqrt(np.sum(~np.isnan(v))) if np.sum(~np.isnan(v)) > 1 else np.nan
                      for v in by_conditions]

    return mice_values, by_conditions, mean_conditions, sem_conditions


def pairwise_ttest_title(by_conditions, var_names, decimals=3):
    """ Runs two-sided paired t-tests for every pairwise combination of conditions,
    Holm-Bonferroni corrects across all of them """
    n_conditions = len(by_conditions)
    pairs = list(combinations(range(n_conditions), 2))

    raw_pvalues = []
    labels = []
    for i, j in pairs:
        _, p = stats.ttest_rel(by_conditions[i], by_conditions[j],
                                alternative='two-sided', nan_policy='omit')
        raw_pvalues.append(p / 2)
        name_i = var_names[i].replace('\n', ' ').strip()
        name_j = var_names[j].replace('\n', ' ').strip()
        labels.append(f'{name_i} vs {name_j}')

    if len(raw_pvalues) > 1:
        _, corrected_pvalues, _, _ = multipletests(raw_pvalues, alpha=0.05, method='holm')
    else:
        corrected_pvalues = raw_pvalues

    return '\n'.join(f'{label}: p = {round(p, decimals)}' for label, p in zip(labels, corrected_pvalues))


def save_figure(figures_path, figure_name):
    base_name = figure_name.rsplit('.', 1)[0] if '.' in figure_name else figure_name
    plt.savefig(join(figures_path, f'{base_name}.jpg'))
    plt.savefig(join(figures_path, f'{base_name}.svg'))


def bar_plot_between_days(all_data, reward, day, var_names, figure_name):
    """Bar plot comparing several trial-type values from one day"""

    values_to_get_list = [f'{reward}_reward_peaks', f'{reward}_omission_reward_peaks',
                          f'{reward}_surprise_reward_peaks', 'neutral_reward_peaks']
    colors = ['darkslategray', 'dimgrey', 'rebeccapurple', 'dimgrey']
    mice_values, by_conditions, mean_conditions, sem_conditions = get_data(all_data, values_to_get_list, day)

    plt.figure(figsize=[15, 12])

    plt.bar(var_names, mean_conditions, yerr=sem_conditions, color=colors, capsize=6, error_kw={'elinewidth': 2})
    plt.axhline(y=0, linewidth=0.75, color='k')
    for mouse in mice_values:
        plt.plot(var_names, mouse, color='lightgray', alpha=0.7)
    plt.ylabel('Dopamine peak', fontsize=15)

    # All pairwise paired t-tests between conditions, Holm-Bonferroni corrected
    # across the full set of comparisons, one labeled line per comparison.
    title_str = pairwise_ttest_title(by_conditions, var_names)
    n_comparisons = len(by_conditions) * (len(by_conditions) - 1) // 2
    title_fontsize = 17 if n_comparisons <= 2 else 13
    plt.title(title_str, fontsize=title_fontsize)

    save_figure(SAVE_PATH, figure_name)
    plt.close()


def visualize(all_mice_data):
    """Save the two summary bar plots: water-side trial types (drank, water
    omission, water surprise, neutral) on the thirsty day, and food-side
    trial types (ate, food omission, food surprise, neutral) on the hungry day."""
    bar_plot_between_days(
        all_mice_data, 'water', VISUALIZE_DAYS_ORDER[0],
        [f'drank\n(thirsty)', f'water omission\n(thirsty)', f'water surprise\n(thirsty)', f'neutral\n(thirsty)'],
        'Drank_omission_surprise.jpg')

    bar_plot_between_days(
        all_mice_data, 'food', VISUALIZE_DAYS_ORDER[3],
        [f'ate\n(hungry)', f'food omission\n(hungry)', f'food surprise\n(hungry)', f'neutral\n(hungry)'],
        'Ate_omission_surprise.jpg')


def main():
    all_mice_data = []
    for mouse_dict in ALL_MICE:
        mouse = Mouse(mouse_dict)
        mouse_data = RewardOmissionSurprise(mouse).run()
        all_mice_data.append(mouse_data)
    visualize(all_mice_data)
    print('finished visualize dopamine')


if __name__ == '__main__':
    main()