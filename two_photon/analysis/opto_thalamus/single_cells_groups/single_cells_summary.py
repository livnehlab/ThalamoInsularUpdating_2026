"""Single cells of the opto week, grouped by how their reward response changed under the light.

Every cell is measured twice in one pass: the immediate effect, the trials right after the
light starts against the ones before it, and the long term effect, the trials after the light
ends against the same ones before it. A cell is kept only if the two control days classify it
the same way.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from os.path import join
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator
from multiprocessing import Pool
from collections import defaultdict
from itertools import combinations
from scipy import stats
from statsmodels.stats.multitest import multipletests

from core.config import *
from core.mouse import Mouse
from core.main_analyzer import MainAnalyzer
from analysis.opto_thalamus.single_cells_groups.single_cells_analyzer import *

plt.rcParams['svg.fonttype'] = 'none'

MICE = OPTO_MICE
REWARDS = ('water', 'food')

PATH = join(RESULTS_PATH, 'opto_thalamus', 'single_cells')

N_DAYS = 3  # the two control days and the opto day
SEC_PRE_REWARD = 4  # seconds of the trace kept before the reward onset
SEC_POST_REWARD = 5  # seconds of the trace kept after the reward onset
SEC_RESPONSE_WINDOW = 2  # seconds from the reward onset the response of a cell is taken over


class SatiationVisualizationAmplitude(SingleCellsAnalyzer):
    """The cells of one mouse, classified by their change in both windows of the opto day."""

    def __init__(self, mouse, reward, *args, **kwargs):
        super().__init__(mouse.week, reward, *args, **kwargs)
        self.mouse = mouse
        self.days = [day for day in mouse.days if day.name[-1] != 'b']
        self.sec_hz = mouse.sec_hz
        self.color = 'darkblue' if reward == 'water' else 'darkred'
        self.main_analyzer = MainAnalyzer(self.sec_hz)
        self.frames_pre_reward = int(self.sec_hz * SEC_PRE_REWARD)
        self.frames_post_reward = int(self.sec_hz * SEC_POST_REWARD)
        self.frames_response = int(self.sec_hz * SEC_RESPONSE_WINDOW)

    def cell_trial_responses(self, index, onsets, cell):
        """The trace of one cell in every trial of index, baseline subtracted and aligned to the reward."""
        trials = pd.DataFrame([cell[i] for i in index])
        bl_sub = trials.sub(trials.iloc[:, :self.main_analyzer.frames_pre_trial].mean(axis=1), axis=0)

        reward_responses = [
            bl_sub.iloc[i][max(0, onsets[i] - self.frames_pre_reward):
                           onsets[i] + self.frames_post_reward].values
            for i in range(len(bl_sub))
        ]
        return pd.DataFrame(reward_responses)

    def cell_mean_response(self, index, onsets, cell):
        """The mean trace of one cell over the trials of index."""
        return self.cell_trial_responses(index, onsets, cell).mean(axis=0)

    def collect_traces_one_day(self, day):
        """The mean trace of every cell, in each of the three windows of one day."""
        day_data = day.load_data_dict()
        cells = self.main_analyzer.min_max_normalization(day_data['cells'])

        index, windows = self.window_indices(day)
        onsets = self.load_reward_onsets(day)

        traces = {}
        with Pool() as pool:
            for window_name, window_index in windows.items():
                window_onsets = [onsets[i] for i, trial in enumerate(index) if trial in window_index]
                traces[window_name] = pool.starmap(
                    self.cell_mean_response,
                    [(window_index, window_onsets, cell) for cell in cells])

        return traces

    def window_scalars(self, window_traces):
        """The response of every cell in one window, the mean of its trace after the reward."""
        return [np.mean(trace[self.frames_pre_reward: self.frames_pre_reward + self.frames_response])
                for trace in window_traces]

    def collect_days(self):
        """The traces and the responses of every day, with the responsive cells of the control days."""
        if len(self.days) != N_DAYS:
            raise ValueError(f'{self.mouse.name}: expected {N_DAYS} days, got {len(self.days)}')

        all_day_data = np.load(
            join(self.week.data_dir_path, 'dict_mean_responses_per_trial.npy'),
            allow_pickle=True)[()]

        days_traces, days_scalars, day_responsive = [], [], []
        for day_i, day in enumerate(self.days):
            traces = self.collect_traces_one_day(day)
            days_traces.append(traces)
            days_scalars.append({name: self.window_scalars(window_traces)
                                 for name, window_traces in traces.items()})
            # Responsiveness is taken from the whole day, so it comes from the saved responses
            if day_i in (0, 1):
                day_responsive.append(compute_responsive_one_day(all_day_data[f'day{day_i + 1}_reward']))

        return days_traces, days_scalars, day_responsive

    def classify_cells(self, scalars):
        """The group of every cell of one day, and whether it is an inhibited one."""
        start_means, end_means = scalars
        n_cells = len(start_means)

        classification = np.full(n_cells, DICT_RESPONSES_TYPES['no_change'], dtype=int)
        is_inhibition = np.zeros(n_cells, dtype=bool)

        for i in range(n_cells):
            s_mean = start_means[i]
            e_mean = end_means[i]
            abs_s = abs(s_mean)
            abs_e = abs(e_mean)

            start_negligible = (abs_s < NEGLIGIBLE_RATIO * abs_e) if abs_e != 0 else False
            if start_negligible:
                is_inhibition[i] = e_mean <= 0
            else:
                is_inhibition[i] = s_mean <= 0

            lower_bound = min(NO_CHANGE_RATIO_LOW * s_mean, NO_CHANGE_RATIO_HIGH * s_mean)
            upper_bound = max(NO_CHANGE_RATIO_LOW * s_mean, NO_CHANGE_RATIO_HIGH * s_mean)
            is_changed = (not (lower_bound <= e_mean <= upper_bound)) \
                and (abs(s_mean - e_mean) >= NO_CHANGE_MIN_ABS_DELTA)

            if is_changed:
                classification[i] = assign_group(s_mean, e_mean)

        return classification.tolist(), is_inhibition.tolist()

    def classify_consistent_cells(self, all_start_means, all_end_means):
        """The cells the two control days classify the same way, and why the others were dropped."""
        cls_day1, inh_day1 = self.classify_cells((all_start_means[0], all_end_means[0]))
        cls_day2, inh_day2 = self.classify_cells((all_start_means[1], all_end_means[1]))

        final, is_inhibition, mismatch_type = [], [], []
        for i in range(len(cls_day1)):
            same_group = cls_day1[i] == cls_day2[i]
            same_sign = inh_day1[i] == inh_day2[i]

            if same_group and same_sign:
                final.append(cls_day1[i])
                mismatch_type.append('included')
            else:
                final.append(-1)
                no_change = DICT_RESPONSES_TYPES['no_change']
                if cls_day1[i] == no_change or cls_day2[i] == no_change:
                    # One day says no change and the other disagrees, so the cell sits on the threshold
                    mismatch_type.append('boundary')
                else:
                    # Both days say the cell changed, but not in the same way
                    mismatch_type.append('real')

            is_inhibition.append(inh_day1[i])

        return final, is_inhibition, mismatch_type

    def group_by_classification(self, all_responses, classification, is_inhibition):
        """The traces of the included cells, gathered by group, by sign and by day."""
        grouped = {
            group: {
                sign_idx: {day_idx: [[], []] for day_idx in range(len(all_responses))}
                for sign_idx in range(2)
            }
            for group in range(len(GROUP_NAMES))
        }

        for i_cell, group in enumerate(classification):
            if group == -1:
                continue
            sign_idx = 1 if is_inhibition[i_cell] else 0
            for day_idx, (start, end) in enumerate(all_responses):
                grouped[group][sign_idx][day_idx][0].append(start[i_cell])
                grouped[group][sign_idx][day_idx][1].append(end[i_cell])

        return grouped

    def visualize(self, grouped, classification, effect_type):
        """One figure per mouse: the traces of every group and day, start against end."""
        n_cells = sum(1 for c in classification if c != -1)
        sign_labels = ['exc', 'inh']
        sign_linestyles = ['-', '--']
        start_end_colors = [self.color, 'green']
        start_end_labels = ['start', 'end']
        day_labels = ['day 1', 'day 2', 'day 3']

        fig, axes = plt.subplots(len(GROUP_NAMES), N_DAYS, figsize=(18, 22))
        fig.suptitle(f'{self.mouse.name} {self.reward} ({effect_type}) satiation groups '
                     f'(amplitude, consistent cells)', fontsize=18)

        for i_group in range(len(GROUP_NAMES)):
            n_in_group = sum(1 for c in classification if c == i_group)
            pct = 100 * n_in_group / n_cells if n_cells > 0 else 0
            n_exc = len(grouped[i_group][0][0][0])
            n_inh = len(grouped[i_group][1][0][0])

            for day_idx in range(N_DAYS):
                ax = axes[i_group][day_idx]
                day_note = '' if day_idx < 2 else ' (observed)'
                ax.set_title(f'{GROUP_NAMES[i_group]} - {day_labels[day_idx]}{day_note}\n'
                             f'({pct:.1f}%, n={n_in_group}: exc={n_exc}, inh={n_inh})', fontsize=9)

                for sign_idx in range(2):
                    for i_plot in range(2):
                        responses = grouped[i_group][sign_idx][day_idx][i_plot]
                        if len(responses) == 0:
                            continue

                        activity = pd.DataFrame(responses)
                        mean = activity.mean()
                        sem = activity.std(ddof=0) / np.sqrt(len(activity))
                        time_axis = (np.arange(len(mean)) - self.frames_pre_reward) / self.sec_hz

                        ax.plot(time_axis, mean, c=start_end_colors[i_plot],
                                linestyle=sign_linestyles[sign_idx],
                                label=f'{start_end_labels[i_plot]} ({sign_labels[sign_idx]})')
                        ax.fill_between(time_axis, mean - sem, mean + sem,
                                        alpha=0.1, color=start_end_colors[i_plot])

                ax.legend(fontsize=7)
                ax.axvline(x=0, linewidth=1, color='black', linestyle=':')
                ax.set_xlabel('time from onset (s)', fontsize=8)

        plt.tight_layout()
        plt.savefig(join(PATH, f'LINEPLOT_{self.mouse.name}_{self.reward}_{effect_type}.jpg'))
        plt.close(fig)

    def classify_and_summarize(self, days_scalars, days_traces, resp_idx, effect_type,
                               pct_responsive, n_responsive, n_cells_total):
        """Classify the responsive cells of one effect type, and collect everything the figures need."""
        all_start_means = [[day['start'][i] for i in resp_idx] for day in days_scalars]
        all_end_means = [[day[effect_type][i] for i in resp_idx] for day in days_scalars]
        all_traces = [([day['start'][i] for i in resp_idx], [day[effect_type][i] for i in resp_idx])
                      for day in days_traces]

        classification, is_inhibition, mismatch_type = self.classify_consistent_cells(
            all_start_means, all_end_means)

        # Every cell counted here is a responsive one, so the percentages are out of those
        n_total = len(classification)
        n_consistent = sum(1 for c in classification if c != -1)
        print(f'\n[{effect_type}] {self.mouse.name}: {n_consistent}/{n_total} '
              f'consistent cells (of responsive)')
        for group in range(len(GROUP_NAMES)):
            n_group = sum(1 for c in classification if c == group)
            print(f'  {GROUP_NAMES[group]:>13}: {n_group} ({100 * n_group / n_total:.1f}%)')

        n_boundary = sum(1 for m in mismatch_type if m == 'boundary')
        n_real = sum(1 for m in mismatch_type if m == 'real')
        print(f'  excluded breakdown: boundary={n_boundary} ({100 * n_boundary / n_total:.1f}%), '
              f'real={n_real} ({100 * n_real / n_total:.1f}%)')

        group_pcts = [100 * sum(1 for c in classification if c == group) / n_consistent
                      if n_consistent > 0 else 0
                      for group in range(len(GROUP_NAMES))]

        indexes_by_type = {
            group: {
                sign_idx: [i for i, c in enumerate(classification)
                           if c == group and is_inhibition[i] == bool(sign_idx)]
                for sign_idx in range(2)
            }
            for group in range(len(GROUP_NAMES))
        }

        deltas_by_day = [np.array(all_start_means[day_idx]) - np.array(all_end_means[day_idx])
                         for day_idx in range(N_DAYS)]

        grouped = self.group_by_classification(all_traces, classification, is_inhibition)
        self.visualize(grouped, classification, effect_type)

        return {
            'mouse_name': self.mouse.name,
            'deltas_by_day': deltas_by_day,
            'indexes_by_type': indexes_by_type,
            'group_pcts': group_pcts,
            'pct_included': 100 * n_consistent / n_total,
            'included_mask': np.array([c != -1 for c in classification]),
            'mismatch_type': np.array(mismatch_type),
            'pct_responsive': pct_responsive,
            'n_responsive': n_responsive,
            'n_cells_total': n_cells_total,
            'days_activity': all_traces,
            'sec_hz': self.sec_hz,
        }

    def run(self):
        """Both effect types of one mouse, from one pass over its days."""
        days_traces, days_scalars, day_responsive = self.collect_days()

        responsive_mask = day_responsive[0] | day_responsive[1]
        n_cells_total = len(responsive_mask)
        n_responsive = int(np.sum(responsive_mask))
        pct_responsive = 100 * n_responsive / n_cells_total
        print(f'{self.mouse.name}: {n_responsive}/{n_cells_total} '
              f'responsive cells ({pct_responsive:.1f}%)')

        resp_idx = np.where(responsive_mask)[0]
        return {effect_type: self.classify_and_summarize(
            days_scalars, days_traces, resp_idx, effect_type,
            pct_responsive, n_responsive, n_cells_total)
            for effect_type in EFFECT_TYPES}


def paired_ttest_holm(per_day_deltas):
    """Holm corrected paired t-test between every two days, over the same cells."""
    pairs = list(combinations(range(N_DAYS), 2))
    if any(len(per_day_deltas[day]) < 2 for day in range(N_DAYS)):
        return {pair: np.nan for pair in pairs}

    raw_pvals = [stats.ttest_rel(per_day_deltas[day1], per_day_deltas[day2])[1] / 2 for day1, day2 in pairs]
    _, corrected_pvals, _, _ = multipletests(raw_pvals, method='holm')
    return dict(zip(pairs, corrected_pvals))


def pooled_deltas(all_results, i_group, sign_idx):
    """The delta of every cell of one group, over the mice, day by day."""
    per_day_deltas = [[] for _ in range(N_DAYS)]
    for result in all_results:
        cell_ids = result['indexes_by_type'][i_group][sign_idx]
        for day_idx in range(N_DAYS):
            for cell in cell_ids:
                per_day_deltas[day_idx].append(result['deltas_by_day'][day_idx][cell])
    return per_day_deltas


def collect_all_cells(all_results):
    """The traces of every included cell of every mouse, gathered by group, sign and day."""
    pool_data = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(list))))

    for result in all_results:
        for group_idx in range(len(GROUP_NAMES)):
            for sign_idx in range(2):
                cell_ids = result['indexes_by_type'][group_idx][sign_idx]
                for day_idx, (start, end) in enumerate(result['days_activity']):
                    for cell in cell_ids:
                        pool_data[group_idx][sign_idx][day_idx][0].append(start[cell])
                        pool_data[group_idx][sign_idx][day_idx][1].append(end[cell])

    return pool_data


def plot_line_summary(all_results, reward, effect_type, sec_hz):
    """The mean trace of every group and day over the mice, pooled by cell."""
    day_labels = ['day 1', 'day 2', 'day 3']
    sign_labels = ['exc', 'inh']
    sign_linestyles = ['-', '--']
    start_end_colors = ['darkblue' if reward == 'water' else 'darkred', 'green']
    start_end_labels = ['start', 'end']

    frames_pre_reward = int(sec_hz * SEC_PRE_REWARD)

    data = collect_all_cells(all_results)

    fig, axes = plt.subplots(len(GROUP_NAMES), N_DAYS, figsize=(18, 22))
    fig.suptitle(f'SUMMARY {reward} ({effect_type}) - pooled cells '
                 f'(amplitude, consistent cells)', fontsize=18)

    for i_group in range(len(GROUP_NAMES)):
        for day_idx in range(N_DAYS):
            ax = axes[i_group][day_idx]
            day_note = '' if day_idx < 2 else ' (observed)'

            ax.set_title(f'{GROUP_NAMES[i_group]} - {day_labels[day_idx]}{day_note}', fontsize=8)

            for sign_idx in range(2):
                for i_plot in range(2):
                    series = data[i_group][sign_idx][day_idx][i_plot]
                    if len(series) == 0:
                        continue

                    activity = pd.DataFrame(series)
                    mean = activity.mean()
                    sem = activity.std(ddof=0) / np.sqrt(len(activity))
                    time_axis = (np.arange(len(mean)) - frames_pre_reward) / sec_hz

                    ax.plot(time_axis, mean, c=start_end_colors[i_plot],
                            linestyle=sign_linestyles[sign_idx],
                            label=f'{start_end_labels[i_plot]} ({sign_labels[sign_idx]})')
                    ax.fill_between(time_axis, mean - sem, mean + sem,
                                    alpha=0.1, color=start_end_colors[i_plot])

            ax.legend(fontsize=7)
            ax.axvline(x=0, linewidth=1, color='black', linestyle=':')
            ax.set_xlabel('time from onset (s)', fontsize=8)

    plt.tight_layout()
    plt.savefig(join(PATH, f'LINEPLOT_SUMMARY_{reward}_{effect_type}_pooled.jpg'))
    plt.close(fig)


def plot_percent_summary(results_by_effect, reward):
    """One figure per reward: the cells kept in each effect, and how they split between the groups."""
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    rng = np.random.default_rng(0)

    ax = axes[0]
    bar_means, n_cells_str, cells_per_mouse_str = {}, {}, {}
    for i, effect_type in enumerate(EFFECT_TYPES):
        pct_values = [r['pct_included'] for r in results_by_effect[effect_type]]
        mean_pct = np.mean(pct_values) if pct_values else 0
        sem_pct = np.std(pct_values) / np.sqrt(len(pct_values)) if len(pct_values) > 0 else 0
        bar_means[effect_type] = mean_pct

        n_responsive_total = sum(len(r['included_mask']) for r in results_by_effect[effect_type])
        n_included_total = sum(int(r['included_mask'].sum()) for r in results_by_effect[effect_type])
        n_cells_str[effect_type] = f'{n_included_total}/{n_responsive_total} cells'

        n_included_per_mouse = [int(r['included_mask'].sum()) for r in results_by_effect[effect_type]]
        mean_n = np.mean(n_included_per_mouse) if n_included_per_mouse else 0
        std_n = np.std(n_included_per_mouse) if n_included_per_mouse else 0
        cells_per_mouse_str[effect_type] = f'{mean_n:.0f}±{std_n:.0f}'

        ax.bar(i, mean_pct, yerr=sem_pct, color='gray', capsize=5,
               edgecolor='black', linewidth=1, width=0.5, zorder=1)
        x_jitter = rng.uniform(-0.08, 0.08, size=len(pct_values))
        for xi, val in zip(x_jitter, pct_values):
            ax.scatter(i + xi, val, c='black', s=25, zorder=2)

    ax.set_xticks(np.arange(len(EFFECT_TYPES)))
    ax.set_xticklabels(EFFECT_TYPES)
    ax.set_ylabel('% of cells included')
    bar_values_str = ' | '.join(
        f'{effect_type}={bar_means[effect_type]:.1f}% ({n_cells_str[effect_type]}, '
        f'{cells_per_mouse_str[effect_type]} cells/mouse)' for effect_type in EFFECT_TYPES)
    ax.set_title(f'{reward}: % cells included (mean ± SEM)\n{bar_values_str}', fontsize=9)

    for ax, effect_type in zip(axes[1:], EFFECT_TYPES):
        all_results = results_by_effect[effect_type]
        group_pcts_per_mouse = defaultdict(list)
        for result in all_results:
            for group_idx, pct in enumerate(result['group_pcts']):
                group_pcts_per_mouse[group_idx].append(pct)

        means = [np.mean(group_pcts_per_mouse[group]) for group in range(len(GROUP_NAMES))]
        sems = [np.std(group_pcts_per_mouse[group]) / np.sqrt(len(group_pcts_per_mouse[group]))
                if len(group_pcts_per_mouse[group]) > 0 else 0
                for group in range(len(GROUP_NAMES))]

        # The cells of every group over all the mice, not the mean of the per mouse percentages
        n_per_group = [sum(len(r['indexes_by_type'][group][0]) + len(r['indexes_by_type'][group][1])
                           for r in all_results)
                       for group in range(len(GROUP_NAMES))]

        xg = np.arange(len(GROUP_NAMES))
        ax.bar(xg, means, yerr=sems, color=GROUP_COLORS, capsize=5,
               edgecolor='black', linewidth=1, zorder=1)
        for result in all_results:
            ax.plot(xg, result['group_pcts'], c='black', marker='o', markersize=4,
                    linewidth=0.8, zorder=2)

        y_top = max((m + s) for m, s in zip(means, sems)) if means else 1
        y_offset = y_top * 0.03 if y_top > 0 else 0.5
        for group in xg:
            ax.text(group, means[group] + sems[group] + y_offset,
                    f'{means[group]:.1f}%\n(n={n_per_group[group]})',
                    ha='center', va='bottom', fontsize=8)

        ax.set_ylim(0, y_top + y_offset * 6)
        ax.set_xticks(xg)
        ax.set_xticklabels(GROUP_NAMES, rotation=15)
        ax.set_ylabel('% of consistent cells')
        ax.set_title(f'{reward} ({effect_type}): group distribution')

    pct_responsive_values = [r['pct_responsive'] for effect_type in EFFECT_TYPES
                             for r in results_by_effect[effect_type]]
    mean_pct_responsive = np.mean(pct_responsive_values) if pct_responsive_values else 0

    fig.suptitle(f'{reward}: percent summary - cells included & group distribution (short vs. long)\n'
                 f'responsive cells: {mean_pct_responsive:.1f}% of all cells (mean across mice)',
                 fontsize=15)
    plt.tight_layout()
    plt.savefig(join(PATH, f'BARPLOT_{reward}_percent_summary.jpg'))
    plt.close(fig)


def plot_delta_barplot(all_results, reward, effect_type):
    """One figure per effect type: the delta of every group and day, split by excited and inhibited."""
    sign_labels = ['exc', 'inh']
    bar_width = 0.2
    sign_gap = 0.55  # between the excited and the inhibited cluster

    fig, axes = plt.subplots(1, len(GROUP_NAMES), figsize=(20, 7), sharey=True)
    fig.suptitle(f'SUMMARY {reward} - {effect_type} opto effect - '
                 f'start - end delta per cell per day (mean ± SEM)\n'
                 f'one-tailed paired t-test, Holm-corrected', fontsize=15)

    cluster_width = N_DAYS * bar_width

    for i_group in range(len(GROUP_NAMES)):
        ax = axes[i_group]
        ax.set_title(GROUP_NAMES[i_group], fontsize=11, color=GROUP_COLORS[i_group])

        x_tick_positions, x_tick_labels, all_y_tops = [], [], []
        bracket_data = {}

        for sign_idx in range(2):
            cluster_x = sign_idx * (cluster_width + sign_gap)
            per_day_deltas = pooled_deltas(all_results, i_group, sign_idx)
            bar_tops, bar_x_pos = [], []

            for day_idx in range(N_DAYS):
                x_pos = cluster_x + day_idx * bar_width
                deltas = per_day_deltas[day_idx]

                if len(deltas) == 0:
                    bar_tops.append(0)
                    bar_x_pos.append(x_pos)
                    continue

                mean_d = np.mean(deltas)
                sem_d = np.std(deltas) / np.sqrt(len(deltas))
                color = GROUP_COLORS[i_group] if day_idx == 2 else ['#555555', '#888888'][day_idx]

                ax.bar(x_pos, mean_d, width=bar_width * 0.85,
                       color=color, edgecolor='black', linewidth=0.8)
                ax.errorbar(x_pos, mean_d, yerr=sem_d,
                            fmt='none', color='black', capsize=3, linewidth=1)

                bar_tops.append(mean_d + sem_d if mean_d >= 0 else mean_d - sem_d)
                bar_x_pos.append(x_pos)

            bracket_data[sign_idx] = {'per_day_deltas': per_day_deltas,
                                      'bar_tops': bar_tops, 'bar_x_pos': bar_x_pos}
            all_y_tops.extend(bar_tops)
            x_tick_positions.append(cluster_x + bar_width)
            x_tick_labels.append(sign_labels[sign_idx])

        y_range = max(all_y_tops) - min(all_y_tops) if all_y_tops else 1
        step = y_range * 0.13 if y_range != 0 else 0.1

        for sign_idx in range(2):
            per_day_deltas = bracket_data[sign_idx]['per_day_deltas']
            bar_tops = bracket_data[sign_idx]['bar_tops']
            bar_x_pos = bracket_data[sign_idx]['bar_x_pos']

            pairwise_ps = paired_ttest_holm(per_day_deltas)
            pairs = list(combinations(range(N_DAYS), 2))
            bracket_levels = {(0, 1): 0, (1, 2): 1, (0, 2): 2}

            y_anchor = max(bar_tops) if any(t > 0 for t in bar_tops) else min(bar_tops)
            bracket_base = y_anchor + (step * 0.5 if y_anchor >= 0 else -step * 0.5)

            for day1, day2 in pairs:
                p_label = format_p(pairwise_ps.get((day1, day2), np.nan))
                level = bracket_levels[(day1, day2)]
                x_left = bar_x_pos[day1]
                x_right = bar_x_pos[day2]
                tick_h = step * 0.15

                if y_anchor >= 0:
                    y_line = bracket_base + level * step
                    ax.plot([x_left, x_left, x_right, x_right],
                            [y_line - tick_h, y_line, y_line, y_line - tick_h],
                            color='black', linewidth=0.7)
                    ax.text((x_left + x_right) / 2, y_line + step * 0.05,
                            p_label, ha='center', va='bottom', fontsize=7)
                else:
                    y_line = bracket_base - level * step
                    ax.plot([x_left, x_left, x_right, x_right],
                            [y_line + tick_h, y_line, y_line, y_line + tick_h],
                            color='black', linewidth=0.7)
                    ax.text((x_left + x_right) / 2, y_line - step * 0.05,
                            p_label, ha='center', va='top', fontsize=7)

            print(f'  [{GROUP_NAMES[i_group]} / {sign_labels[sign_idx]} / {effect_type}] '
                  f'one-tailed, Holm-Bonferroni: '
                  + ' | '.join(f'day{day1 + 1}vs{day2 + 1}: '
                               f'{format_p(pairwise_ps.get((day1, day2), np.nan))}'
                               for day1, day2 in pairs))

        ax.set_xticks(x_tick_positions)
        ax.set_xticklabels(x_tick_labels, fontsize=8)
        ax.set_xlabel('cell type / sign', fontsize=9)
        ax.axhline(0, color='black', linewidth=0.5)

        if i_group == 0:
            ax.set_ylabel('Δ (start - end, a.u.)', fontsize=9)

    # The brackets can stretch one axis after sharey has synced them, so the limits are set again
    y_min = min(ax.get_ylim()[0] for ax in axes)
    y_max = max(ax.get_ylim()[1] for ax in axes)
    for ax in axes:
        ax.set_ylim(y_min, y_max)
        ax.yaxis.set_major_locator(MultipleLocator(0.05))
        ax.tick_params(axis='y', labelleft=True)

    legend_elements = [
        Patch(facecolor='#555555', edgecolor='black', label='day 1'),
        Patch(facecolor='#888888', edgecolor='black', label='day 2'),
        Patch(facecolor='black', edgecolor='black', label='day 3 (opto) - group color'),
    ]
    fig.legend(handles=legend_elements, loc='upper right', fontsize=9, title='Legend')

    plt.tight_layout()
    plt.savefig(join(PATH, f'DELTA_{reward}_{effect_type}_barplot.jpg'), dpi=200)
    plt.close(fig)


def run_analysis(reward):
    """Both effect types of every opto mouse that has the week of this reward."""
    days_key = f'opto_{reward}_days'
    week_key = f'opto_{reward}_week'

    results_by_effect = {effect_type: [] for effect_type in EFFECT_TYPES}
    for mouse_dict in MICE:
        if week_key not in mouse_dict:
            continue

        mouse = Mouse(mouse_dict, mouse_dict[days_key], mouse_dict[week_key])
        result = SatiationVisualizationAmplitude(mouse, reward).run()

        results_by_effect['short'].append(result['short'])
        # YP83 had a problem towards the end of its opto water day, so it is left out of the long term
        if not (mouse_dict == MOUSE_YP83 and reward == 'water'):
            results_by_effect['long'].append(result['long'])

        print(f'finished {mouse.name}')

    return results_by_effect


def main():
    """Group the cells of every opto mouse and draw every summary, for both rewards."""
    for reward in REWARDS:
        results_by_effect = run_analysis(reward)
        plot_percent_summary(results_by_effect, reward)

        for effect_type, all_results in results_by_effect.items():
            plot_delta_barplot(all_results, reward, effect_type)
            plot_line_summary(all_results, reward, effect_type, all_results[0]['sec_hz'])


if __name__ == '__main__':
    main()
