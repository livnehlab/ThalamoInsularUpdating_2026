"""Satiation of the water responses, controlled for anticipatory licking.

Part of the behaviour-normalized satiation analyses. For every mouse of the
water consumption experiment with optogenetic inhibition, compares cell responses
at the start and end of day 1, and between the start of days 1 and 2, using only
trials with the same number of anticipatory lick frames. Each comparison is summarized
as a correlation and a slope across cells, and the summary figure compares them
across mice with paired t-tests.
"""
import numpy as np
from os.path import join
import matplotlib.pyplot as plt

from core.config import *
from core.mouse import Mouse
from core.visualizer import Visualizer
from core.main_analyzer import MainAnalyzer
from core.experiment_constants import ExperimentConstants
from analysis.satiation.behavior_normalized.satiation_analyzer import (N_TRIALS, barplot_config, matched_responses,
                                                                       correlations_and_slopes, included_mice)


plt.rcParams['svg.fonttype'] = 'none'

MICE = ALL_MICE
DAYS = 'opto_water_days'
WEEK = 'opto_water_week'

PATH = join(RESULTS_PATH, 'satiation', 'behavior', 'anticipatory_licks')


class AnticipatoryLicks(ExperimentConstants):
    """Lick-matched correlations of the water responses of one mouse."""

    def __init__(self, mouse, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.mouse = mouse
        self.days = [d for d in self.mouse.days if d.name[-1] != 'b']
        self.data_dir = mouse.week.data_dir_path
        self.sec_hz = mouse.sec_hz
        self.visualizer = Visualizer(self.sec_hz)
        self.main_analyzer = MainAnalyzer(self.sec_hz)
        self.n_trials = N_TRIALS

    def visualize(self, correlation_pairs):
        """Scatter each pair of responses across cells, one panel per comparison."""
        correlation_names = ['water original', 'water normalized', 'water days 1-2 normalized']
        labels_names = [['start', 'end'], ['start', 'end'], ['start1', 'start2']]
        plt.figure(figsize=(28, 15))
        plt.suptitle(f'{self.mouse.name} rewards - correlations anticipatory licks normalized', size=25)
        for i in range(len(correlation_names)):
            plt.subplot(1, 3, i + 1)
            self.visualizer.plot_scatter(
                correlation_pairs[i], labels_names[i], correlation_names[i], include_slope=True)
        plt.savefig(join(PATH, f'{self.mouse.name}_correlation_anticipatory_licks.jpg'))
        plt.close()

    def compare_licks(self, full_index_start, full_index_end, index_start, index_end, licks_start, licks_end,
                      cells_responses_start, cells_responses_end):
        """Mean response of every cell in two groups of trials, matched on lick count.

        Each trial of the end group is kept if the start group has trials with the
        same number of anticipatory lick frames. Trials with fewer than 2 lick
        frames are never matched. Returns the start and end responses, or
        two empty lists when too few trials were matched.
        """
        relevant_trials_start = []
        relevant_trials_end = []
        for i_trial, trial in enumerate(index_end):
            lick_n = licks_end[i_trial]
            if lick_n == 0:
                continue
            relevant_start = [i for i, v in enumerate(licks_start) if max(1, v - 1) < lick_n < v + 1]
            relevant_start_index = [index_start[i] for i in relevant_start]
            if len(relevant_start) > 0:
                relevant_trials_start.append(relevant_start_index)
                relevant_trials_end.append(trial)

        return matched_responses(full_index_start, full_index_end, relevant_trials_start, relevant_trials_end,
                                 cells_responses_start, cells_responses_end)

    def find_index_onsets(self, day):
        """The drank trials of a day, its first and last N_TRIALS, and their anticipatory lick frames.

        Lick frames are counted from cue onset until the water arrives.
        """
        onsets_dict = np.load(join(self.data_dir, 'water_licks_onsets.npy'), allow_pickle=True)[()]
        onsets_dict_day = onsets_dict[day.name]
        licks = day.load_data_dict()['water_licks']
        index = onsets_dict_day['drank_index']

        cue_onset = self.main_analyzer.frames_pre_trial
        water_arrival = cue_onset + self.main_analyzer.cue_frames
        index_start = index[:self.n_trials]
        index_end = index[-self.n_trials:]
        licks_start = [sum(licks[v][cue_onset:water_arrival]) for v in index_start]
        licks_end = [sum(licks[v][cue_onset:water_arrival]) for v in index_end]

        return index, index_start, index_end, licks_start, licks_end

    def analyze_rewards(self, cells_responses):
        """Lick-matched responses: day 1 start and end, and day 1 start against day 2 start."""
        day1 = self.days[0]
        day2 = self.days[1]

        responses_day1 = cells_responses['day1_reward']
        responses_day2 = cells_responses['day2_reward']

        index1, index_start, index_end, licks_start, licks_end = self.find_index_onsets(day1)
        index2, index_start2, _, licks_start2, _ = self.find_index_onsets(day2)

        responses_start, responses_end = self.compare_licks(
            index1, index1, index_start, index_end, licks_start, licks_end, responses_day1, responses_day1)

        responses_start_between_days, responses_start_day2 = self.compare_licks(
            index1, index2, index_start, index_start2, licks_start, licks_start2, responses_day1, responses_day2)

        return responses_start, responses_end, responses_start_between_days, responses_start_day2

    def load_original_responses(self, dict_responses):
        """Mean response of every cell over the first and last N_TRIALS of day 1, without lick matching."""
        original_start = [np.mean(cell[:self.n_trials]) for cell in dict_responses['day1_reward']]
        original_end = [np.mean(cell[-self.n_trials:]) for cell in dict_responses['day1_reward']]
        return original_start, original_end

    def run(self):
        """Correlation and slope of each comparison."""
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


def create_bar_plots(all_correlations, all_slopes, all_n_cells):
    """Summary figure across mice: correlations and slopes side by side."""
    x_labels = ['water original', 'water normalized', 'water days 1-2 normalized']
    colors = ['gray', 'darkgreen', 'darkred']

    include = included_mice(all_correlations)
    n_cells = [all_n_cells[i] for i in include]

    # Warn about included mice whose slope normalization reference is unreliable
    for i in include:
        if all_slopes[i][2] < 0.1:
            print(f'WARNING: mouse index {i} has days 1-2 slope {all_slopes[i][2]:.3f}; '
                  f'its normalized slopes are distorted')

    fig, axes = plt.subplots(1, 2, figsize=(30, 21))
    fig.suptitle(f'Summary normalized satiation anticipatory licks\n'
                 f'n = {len(include)} mice, cells per mouse: {np.mean(n_cells):.0f} ± {np.std(n_cells):.0f}',
                 size=30)

    barplot_config(axes[0], all_correlations, x_labels, colors, 'correlations', include)
    barplot_config(axes[1], all_slopes, x_labels, colors, 'slopes', include)

    plt.tight_layout()
    plt.savefig(join(PATH, 'summary_normalized_satiation_anticipatory_licks.jpg'))
    plt.savefig(join(PATH, 'summary_normalized_satiation_anticipatory_licks.svg'))
    plt.close()
    return include


def main():
    """Analyse every mouse of the water experiment with optogenetic inhibition, then plot the summary."""
    all_correlations, all_slopes, all_n_cells = [], [], []
    for mouse_dict in MICE:
        if WEEK in mouse_dict.keys():
            mouse = Mouse(mouse_dict, mouse_dict[DAYS], mouse_dict[WEEK])
            corr, slope, n_cells = AnticipatoryLicks(mouse).run()
            all_correlations.append(corr)
            all_slopes.append(slope)
            all_n_cells.append(n_cells)
    include = create_bar_plots(all_correlations, all_slopes, all_n_cells)
    print(f'mice analysed: {len(all_correlations)}, included in the summary: {len(include)}')


if __name__ == '__main__':
    main()
