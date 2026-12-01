"""Single cells of the control days, grouped by how their reward response changed over the day.

Every control day is classified on its own, with its own responsive cells, so this is the
distribution over the groups regardless of how stable a cell is between the days.
"""
import numpy as np
import matplotlib.pyplot as plt
from os.path import join

from core.config import *
from core.mouse import Mouse
from analysis.opto_thalamus.single_cells_groups.single_cells_analyzer import *

plt.rcParams['svg.fonttype'] = 'none'

MICE = OPTO_MICE
REWARDS = ('water', 'food')

PATH = join(RESULTS_PATH, 'opto_thalamus', 'single_cells')
DAY_LABELS = ['day 1', 'day 2']

N_CONTROL_DAYS = 2  # the opto day is left out, every day here is classified on its own


class PercentGroupsPerDay(SingleCellsAnalyzer):
    """The cells of the control days of one mouse, classified day by day and effect by effect."""

    def __init__(self, mouse, reward, *args, **kwargs):
        super().__init__(mouse.week, reward, *args, **kwargs)
        self.mouse = mouse
        self.days = [day for day in mouse.days if day.name[-1] != 'b'][:N_CONTROL_DAYS]

    def classify_cells(self, start_means, end_means):
        """The group of every cell of one day."""
        classification = np.full(len(start_means), DICT_RESPONSES_TYPES['no_change'], dtype=int)

        for i, (s_mean, e_mean) in enumerate(zip(start_means, end_means)):
            lower_bound = min(NO_CHANGE_RATIO_LOW * s_mean, NO_CHANGE_RATIO_HIGH * s_mean)
            upper_bound = max(NO_CHANGE_RATIO_LOW * s_mean, NO_CHANGE_RATIO_HIGH * s_mean)
            is_changed = (not (lower_bound <= e_mean <= upper_bound)) \
                and (abs(s_mean - e_mean) >= NO_CHANGE_MIN_ABS_DELTA)

            if is_changed:
                classification[i] = assign_group(s_mean, e_mean)

        return classification.tolist()

    def summarize_one_day(self, day_means, responsive_mask):
        """The share of the responsive cells of one day that falls in each group, per effect."""
        resp_idx = np.where(responsive_mask)[0]
        start_means = [day_means['start'][i] for i in resp_idx]

        summary = {}
        for effect_type in EFFECT_TYPES:
            end_means = [day_means[effect_type][i] for i in resp_idx]
            classification = self.classify_cells(start_means, end_means)
            summary[effect_type] = [
                100 * sum(1 for c in classification if c == group) / len(classification)
                for group in range(len(GROUP_NAMES))]

        return summary

    def run(self):
        """Both effect types of both control days, from one pass over the days of the mouse."""
        all_day_data = np.load(
            join(self.week.data_dir_path, 'dict_mean_responses_per_trial.npy'),
            allow_pickle=True)[()]

        results = {effect_type: {'group_pcts_by_day': [], 'pct_responsive_by_day': [],
                                 'n_responsive_by_day': []}
                   for effect_type in EFFECT_TYPES}

        for day_i, day in enumerate(self.days):
            day_responses = all_day_data[f'day{day_i + 1}_reward']
            responsive_mask = compute_responsive_one_day(day_responses)
            summary = self.summarize_one_day(self.window_means(day, day_responses), responsive_mask)

            n_responsive = int(np.sum(responsive_mask))
            pct_responsive = 100 * n_responsive / len(responsive_mask)
            for effect_type in EFFECT_TYPES:
                results[effect_type]['group_pcts_by_day'].append(summary[effect_type])
                results[effect_type]['pct_responsive_by_day'].append(pct_responsive)
                results[effect_type]['n_responsive_by_day'].append(n_responsive)

        print(f'finished {self.mouse.name}')
        return results


def plot_group_percent_per_day(results_by_effect, reward):
    """One panel per control day and effect type, the mean share of every group over the mice."""
    fig, axes = plt.subplots(N_CONTROL_DAYS, len(EFFECT_TYPES), figsize=(14, 11), sharey=True)
    x_groups = np.arange(len(GROUP_NAMES))

    for day_idx in range(N_CONTROL_DAYS):
        for col_idx, effect_type in enumerate(EFFECT_TYPES):
            ax = axes[day_idx][col_idx]
            all_results = results_by_effect[effect_type]

            group_pcts_per_mouse = [[result['group_pcts_by_day'][day_idx][group]
                                     for result in all_results]
                                    for group in range(len(GROUP_NAMES))]
            means = [np.mean(group_pcts) for group_pcts in group_pcts_per_mouse]
            sems = [np.std(group_pcts) / np.sqrt(len(group_pcts))
                    for group_pcts in group_pcts_per_mouse]

            ax.bar(x_groups, means, yerr=sems, color=GROUP_COLORS, capsize=5,
                   edgecolor='black', linewidth=1, zorder=1)
            for result in all_results:
                ax.plot(x_groups, result['group_pcts_by_day'][day_idx], color='black',
                        linewidth=1, marker='o', markersize=4, zorder=2)

            mean_pct_responsive = np.mean([r['pct_responsive_by_day'][day_idx]
                                           for r in all_results])
            n_responsive_per_mouse = [r['n_responsive_by_day'][day_idx] for r in all_results]

            ax.set_xticks(x_groups)
            ax.set_xticklabels(GROUP_NAMES, rotation=15)
            ax.set_ylabel('% of responsive cells')
            ax.set_title(f'{DAY_LABELS[day_idx]} - {effect_type} effect window\n'
                         f'responsive: {mean_pct_responsive:.1f}% of all cells (mean across mice)\n'
                         f'{np.mean(n_responsive_per_mouse):.0f}±'
                         f'{np.std(n_responsive_per_mouse):.0f} cells/mouse', fontsize=10)

    fig.suptitle(f'{reward}: % of cells per group, per control day (short vs. long)\n'
                 f'(responsiveness computed independently within each day)', fontsize=14)
    plt.tight_layout()

    plt.savefig(join(PATH, f'BARPLOT_{reward}_group_percent_per_day.jpg'), dpi=200)
    plt.close(fig)


def main():
    """Group the control day cells of every opto mouse and draw the summary, for both rewards."""
    for reward in REWARDS:
        days_key = f'opto_{reward}_days'
        week_key = f'opto_{reward}_week'

        results_by_effect = {effect_type: [] for effect_type in EFFECT_TYPES}
        for mouse_dict in MICE:
            if week_key not in mouse_dict:
                continue
            mouse = Mouse(mouse_dict, mouse_dict[days_key], mouse_dict[week_key])
            results = PercentGroupsPerDay(mouse, reward).run()
            for effect_type in EFFECT_TYPES:
                results_by_effect[effect_type].append(results[effect_type])

        plot_group_percent_per_day(results_by_effect, reward)


if __name__ == '__main__':
    main()
