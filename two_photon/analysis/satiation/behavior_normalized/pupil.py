"""Satiation of the reward responses, controlled for pupil size.

Part of the behaviour-normalized satiation analyses. For the mice of the water and
of the food consumption experiments with optogenetic inhibition, compares cell
responses at the start and end of day 1 (for food too, the end of day 1 rather
than day 1b), and between the start of days 1 and 2, using only trials with a similar pupil size during consumption. Each comparison is
summarized as a correlation and a slope across cells, and the summary figure
compares them across mice with paired t-tests, separately for water and food.
"""
import numpy as np
from os.path import join
import matplotlib.pyplot as plt

from core.config import *
from core.mouse import Mouse
from core.visualizer import Visualizer
from core.experiment_constants import ExperimentConstants
from analysis.satiation.behavior_normalized.satiation_analyzer import (N_TRIALS, CONSUMPTION_WINDOW_SEC, barplot_config, matched_responses,
                                correlations_and_slopes, included_mice)

plt.rcParams['svg.fonttype'] = 'none'

MICE = {'water': [MOUSE_YP64, MOUSE_YP81, MOUSE_YP83, MOUSE_YP84, MOUSE_YP86],
        'food': [MOUSE_YP83, MOUSE_YP84, MOUSE_YP86]}

PATH = join(RESULTS_PATH, 'satiation', 'behavior', 'pupil')
PUPIL_TOLERANCE = 0.1
MIN_GOOD_FRAMES = 5


class Pupil(ExperimentConstants):
    """Pupil-matched correlations of the reward responses of one mouse."""

    def __init__(self, mouse, path, reward, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.mouse = mouse
        self.path = path
        self.reward = reward
        self.days = [d for d in self.mouse.days if d.name[-1] != 'b']
        self.data_dir = mouse.week.data_dir_path
        self.sec_hz = mouse.sec_hz
        self.visualizer = Visualizer(self.sec_hz)
        self.n_trials = N_TRIALS

    def visualize(self, correlation_pairs):
        """Scatter each pair of responses across cells, one panel per comparison."""
        correlation_names = [f'{self.reward} original', f'{self.reward} normalized',
                             f'{self.reward} days 1-2 normalized']
        labels_names = [['start', 'end'], ['start', 'end'], ['start1', 'start2']]
        plt.figure(figsize=(28, 15))
        plt.suptitle(f'{self.mouse.name} rewards - pupil normalized', size=25)
        for i in range(len(correlation_names)):
            plt.subplot(1, 3, i + 1)
            self.visualizer.plot_scatter(
                correlation_pairs[i], labels_names[i], correlation_names[i], include_slope=True)
        plt.savefig(join(self.path, f'{self.mouse.name}_pupil.jpg'))
        plt.close()

    def compare_pupil(self, full_index_start, full_index_end, index_start, index_end, pupil_start, pupil_end,
                      cells_responses_start, cells_responses_end):
        """Mean response of every cell in two groups of trials, matched on pupil size.

        Each trial of the end group is kept if the start group has trials whose
        pupil size is within PUPIL_TOLERANCE of it. Returns the start and end
        responses, or two empty lists when too few trials were matched.
        """
        relevant_trials_start = []
        relevant_trials_end = []
        for i_trial, trial in enumerate(index_end):
            pupil_trial = pupil_end[i_trial]
            if pupil_trial == 0:
                continue
            percent_pe = PUPIL_TOLERANCE * pupil_trial
            relevant_start = [i for i, v in enumerate(pupil_start) if v - percent_pe < pupil_trial < v + percent_pe]
            relevant_start_index = [index_start[i] for i in relevant_start]
            if len(relevant_start) > 0:
                relevant_trials_start.append(relevant_start_index)
                relevant_trials_end.append(trial)

        return matched_responses(full_index_start, full_index_end, relevant_trials_start, relevant_trials_end,
                                 cells_responses_start, cells_responses_end)

    def load_pupil_trials(self, day):
        """The filtered pupil trace of every trial of a day."""
        return np.load(join(day.data_dir_path, 'pupil_trials.npy'), allow_pickle=True)[()]['filtered_trials']

    def find_compatible_trials(self, day, onsets_dict, trial_type):
        """The consumed trials of a day, its first and last N_TRIALS, and their mean pupil size.

        The pupil is averaged over the consumption window after the reward onset.
        A trial with no more than MIN_GOOD_FRAMES valid frames in the window gets NaN.
        """
        pupil = self.load_pupil_trials(day)
        onsets_dict_day = onsets_dict[day.name]
        index = onsets_dict_day[f'{trial_type}_index']
        reward_onsets = onsets_dict_day[f'reward_{trial_type}']
        window = CONSUMPTION_WINDOW_SEC * self.sec_hz

        index_start = index[:self.n_trials]
        onsets_start = reward_onsets[:self.n_trials]
        index_end = index[-self.n_trials:]
        onsets_end = reward_onsets[-self.n_trials:]
        pupil_start = [
            np.nanmean(pupil[v][onsets_start[i]: onsets_start[i] + window])
            if sum(~np.isnan(pupil[v][onsets_start[i]: onsets_start[i] + window])) > MIN_GOOD_FRAMES
            else np.nan for i, v in enumerate(index_start)]

        pupil_end = [
            np.nanmean(pupil[v][onsets_end[i]: onsets_end[i] + window])
            if sum(~np.isnan(pupil[v][onsets_end[i]: onsets_end[i] + window])) > MIN_GOOD_FRAMES
            else np.nan for i, v in enumerate(index_end)]

        return index, index_start, index_end, pupil_start, pupil_end

    def analyze_rewards(self, cells_responses):
        """Pupil-matched responses: day 1 start and end, and day 1 start against day 2 start."""
        day1 = self.days[0]
        day2 = self.days[1]
        responses_day1 = cells_responses['day1_reward']
        responses_day2 = cells_responses['day2_reward']

        if self.reward == 'water':
            dict_onsets = np.load(join(self.data_dir, 'water_licks_onsets.npy'), allow_pickle=True)[()]
            trial_type = 'drank'

        else:
            dict_onsets = np.load(join(self.data_dir, 'food_consumption_onsets.npy'), allow_pickle=True)[()]
            trial_type = 'ate'

        index_start_full, index_start, index_end, pupil_start, pupil_end = self.find_compatible_trials(
            day1, dict_onsets, trial_type)
        index_start2_full, index_start2, _, pupil_start2, _ = self.find_compatible_trials(
            day2, dict_onsets, trial_type)

        responses_start, responses_end = self.compare_pupil(
            index_start_full, index_start_full, index_start, index_end, pupil_start, pupil_end,
            responses_day1, responses_day1)

        responses_start_between_days, responses_start_day2 = self.compare_pupil(
            index_start_full, index_start2_full, index_start, index_start2, pupil_start, pupil_start2,
            responses_day1, responses_day2)

        return responses_start, responses_end, responses_start_between_days, responses_start_day2

    def load_original_responses(self, dict_responses):
        """Mean response of every cell over the first and last N_TRIALS of day 1, without pupil matching."""
        original_start = [np.mean(cell[:self.n_trials]) for cell in dict_responses['day1_reward']]
        original_end = [np.mean(cell[-self.n_trials:]) for cell in dict_responses['day1_reward']]
        return original_start, original_end

    def run(self):
        """Correlation and slope of each comparison, and the number of cells of the mouse."""
        cells_responses = np.load(
            join(self.data_dir, 'dict_mean_responses_per_trial.npy'), allow_pickle=True)[()]

        original_start, original_end = self.load_original_responses(cells_responses)
        start, end, start_between_days, start2 = self.analyze_rewards(cells_responses)

        correlations_pairs = [[original_start, original_end], [start, end], [start_between_days, start2]]

        filtered_pairs, all_correlations, all_slopes = correlations_and_slopes(correlations_pairs)
        self.visualize(filtered_pairs)

        n_cells = len(cells_responses['day1_reward'])
        print(f'finished figures creation for {self.mouse.name}')
        return all_correlations, all_slopes, n_cells


def create_bar_plots(all_correlations, all_slopes, all_n_cells, reward):
    """Summary figure across mice for one reward: correlations and slopes side by side."""
    x_labels = [f'{reward} original', f'{reward} normalized', f'{reward} days 1-2 normalized']
    colors = ['gray', 'darkgreen', 'darkred']

    include = included_mice(all_correlations)
    if not include:
        print(f'{reward}: no mouse passed the inclusion criteria, summary figure not created')
        return include
    n_cells = [all_n_cells[i] for i in include]

    # Warn about included mice whose slope normalization reference is unreliable
    for i in include:
        if all_slopes[i][2] < 0.1:
            print(f'WARNING ({reward}): mouse index {i} has days 1-2 slope {all_slopes[i][2]:.3f}; '
                  f'its normalized slopes are distorted')

    fig, axes = plt.subplots(1, 2, figsize=(30, 21))
    fig.suptitle(f'Summary normalized satiation pupil - {reward}\n'
                 f'n = {len(include)} mice, cells per mouse: {np.mean(n_cells):.0f} ± {np.std(n_cells):.0f}',
                 size=30)

    barplot_config(axes[0], all_correlations, x_labels, colors, 'correlations', include)
    barplot_config(axes[1], all_slopes, x_labels, colors, 'slopes', include)

    plt.tight_layout()
    plt.savefig(join(PATH, reward, f'summary_normalized_satiation_pupil_{reward}.jpg'))
    plt.savefig(join(PATH, reward, f'summary_normalized_satiation_pupil_{reward}.svg'))
    plt.close()
    return include


def main():
    """Analyse the water and the food mice, then plot a summary for each reward."""
    for reward, mice in MICE.items():
        week_type = f'opto_{reward}_week'
        days = f'opto_{reward}_days'
        path = join(PATH, reward)
        all_correlations, all_slopes, all_n_cells = [], [], []
        for mouse_dict in mice:
            mouse = Mouse(mouse_dict, mouse_dict[days], mouse_dict[week_type])
            corr, slope, n_cells = Pupil(mouse, path, reward).run()
            all_correlations.append(corr)
            all_slopes.append(slope)
            all_n_cells.append(n_cells)
        include = create_bar_plots(all_correlations, all_slopes, all_n_cells, reward)
        print(f'{reward}: mice analysed: {len(all_correlations)}, included in the summary: {len(include)}')


if __name__ == '__main__':
    main()
