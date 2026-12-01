"""Single cells of the control days, grouped under a deliberately lower bar for a change.

A cell counts as changed on the ratio alone, with no minimum absolute delta, and the two
control days are merged even when they disagree, as long as they point the same way. The
figure is how many cells pass as stable once the bar is this low.
"""
import numpy as np
import matplotlib.pyplot as plt
from os.path import join
from collections import defaultdict

from core.config import *
from core.mouse import Mouse
from analysis.opto_thalamus.single_cells_groups.single_cells_analyzer import *

plt.rcParams['svg.fonttype'] = 'none'

MICE = OPTO_MICE
REWARDS = ('water', 'food')

PATH = join(RESULTS_PATH, 'opto_thalamus', 'single_cells')

N_CONTROL_DAYS = 2  # the cells are merged over the two control days, the opto day is left out


class LessStrictClassification(SingleCellsAnalyzer):
    """The cells of the control days of one mouse, merged over the days under the lower bar."""

    def __init__(self, mouse, reward, *args, **kwargs):
        super().__init__(mouse.week, reward, *args, **kwargs)
        self.mouse = mouse
        self.days = [day for day in mouse.days if day.name[-1] != 'b'][:N_CONTROL_DAYS]

    def classify_one_day(self, start_means, end_means):
        """The group of every cell of one day, and whether it is an inhibited one."""
        classification = np.full(len(start_means), DICT_RESPONSES_TYPES['no_change'], dtype=int)
        is_inhibition = np.zeros(len(start_means), dtype=bool)

        for i, (s_mean, e_mean) in enumerate(zip(start_means, end_means)):
            abs_s = abs(s_mean)
            abs_e = abs(e_mean)

            start_negligible = (abs_s < NEGLIGIBLE_RATIO * abs_e) if abs_e != 0 else False
            is_inhibition[i] = e_mean <= 0 if start_negligible else s_mean <= 0

            # No minimum absolute delta here, the ratio alone decides. Min and max keep the
            # band right for a negative start
            lower_bound = min(NO_CHANGE_RATIO_LOW * s_mean, NO_CHANGE_RATIO_HIGH * s_mean)
            upper_bound = max(NO_CHANGE_RATIO_LOW * s_mean, NO_CHANGE_RATIO_HIGH * s_mean)
            if not lower_bound <= e_mean <= upper_bound:
                classification[i] = assign_group(s_mean, e_mean)

        return classification.tolist(), is_inhibition.tolist()

    @staticmethod
    def combine_cell(cls1, inh1, delta1, cls2, inh2, delta2):
        """The group of one cell over the two days, or None when they cannot be merged."""
        no_change = DICT_RESPONSES_TYPES['no_change']
        opposite = DICT_RESPONSES_TYPES['opposite_sign']

        if cls1 == no_change and cls2 == no_change:
            return no_change, inh1

        # One day saw no change: the other decides, as long as both moved the same way
        if cls1 == no_change or cls2 == no_change:
            other_cls = cls2 if cls1 == no_change else cls1
            other_inh = inh2 if cls1 == no_change else inh1
            if other_cls == opposite or np.sign(delta1) != np.sign(delta2):
                return None, None
            return other_cls, other_inh

        if cls1 == opposite and cls2 == opposite:
            return (opposite, inh1) if inh1 == inh2 else (None, None)

        # One day flipped sign and the other only changed amplitude: the flip wins, unless
        # the other day says the response grew
        if cls1 == opposite or cls2 == opposite:
            other_cls = cls2 if cls1 == opposite else cls1
            if other_cls == DICT_RESPONSES_TYPES['stronger']:
                return None, None
            return opposite, (inh1 if cls1 == opposite else inh2)

        return (cls1, inh1) if cls1 == cls2 and inh1 == inh2 else (None, None)

    def merge_days(self, days_means, responsive_mask, effect_type):
        """The share of the responsive cells that merges into each group, and how many merged."""
        classifications, inhibitions, deltas = [], [], []
        for day_means in days_means:
            classification, is_inhibition = self.classify_one_day(
                day_means['start'], day_means[effect_type])
            classifications.append(classification)
            inhibitions.append(is_inhibition)
            deltas.append(np.array(day_means['start']) - np.array(day_means[effect_type]))

        merged = []
        for i in np.where(responsive_mask)[0]:
            group, _ = self.combine_cell(classifications[0][i], inhibitions[0][i], deltas[0][i],
                                         classifications[1][i], inhibitions[1][i], deltas[1][i])
            if group is not None:
                merged.append(group)

        group_pcts = [100 * merged.count(group) / len(merged)
                      for group in range(len(GROUP_NAMES))]
        return group_pcts, len(merged)

    def run(self):
        """Both effect types of the mouse, from one pass over its control days."""
        all_day_data = np.load(
            join(self.week.data_dir_path, 'dict_mean_responses_per_trial.npy'),
            allow_pickle=True)[()]

        days_responses = [all_day_data[f'day{day_i + 1}_reward']
                          for day_i in range(N_CONTROL_DAYS)]
        days_means = [self.window_means(day, day_responses)
                      for day, day_responses in zip(self.days, days_responses)]

        responsive_mask = np.logical_or.reduce(
            [compute_responsive_one_day(day_responses) for day_responses in days_responses])
        n_responsive = int(np.sum(responsive_mask))

        results = {}
        for effect_type in EFFECT_TYPES:
            group_pcts, n_included = self.merge_days(days_means, responsive_mask, effect_type)
            results[effect_type] = {
                'group_pcts': group_pcts,
                'n_included': n_included,
                'pct_responsive': 100 * n_responsive / len(responsive_mask),
                'pct_included_of_responsive': 100 * n_included / n_responsive,
            }

        print(f'finished {self.mouse.name}')
        return results


def plot_stability_summary(results_by_effect, reward):
    """Three panels: the cells that merged under the lower bar, and how they split by effect."""
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    rng = np.random.default_rng(0)

    ax = axes[0]
    bar_means, n_included_stats, pct_responsive_all = {}, {}, []
    for i, effect_type in enumerate(EFFECT_TYPES):
        all_results = results_by_effect[effect_type]
        pct_values = [result['pct_included_of_responsive'] for result in all_results]
        n_included_values = [result['n_included'] for result in all_results]
        pct_responsive_all.extend(result['pct_responsive'] for result in all_results)

        bar_means[effect_type] = np.mean(pct_values)
        n_included_stats[effect_type] = (np.mean(n_included_values), np.std(n_included_values))

        ax.bar(i, np.mean(pct_values), yerr=np.std(pct_values) / np.sqrt(len(pct_values)),
               color='gray', capsize=5, edgecolor='black', linewidth=1, width=0.5, zorder=1)
        x_jitter = rng.uniform(-0.08, 0.08, size=len(pct_values))
        for xi, value in zip(x_jitter, pct_values):
            ax.scatter(i + xi, value, c='black', s=25, zorder=2)

    ax.set_xticks(np.arange(len(EFFECT_TYPES)))
    ax.set_xticklabels(EFFECT_TYPES)
    ax.set_ylim(0, 100)
    ax.set_ylabel('% stable of responsive cells')
    ax.set_title(f'{reward}: % stable of responsive (mean ± SEM)\n'
                 f'responsive: {np.mean(pct_responsive_all):.1f}% of all cells '
                 f'(mean across mice)\n'
                 + ' | '.join(f'{effect_type}={bar_means[effect_type]:.1f}%'
                              for effect_type in EFFECT_TYPES) + '\n'
                 + ' | '.join(f'{effect_type} n_included={n_included_stats[effect_type][0]:.1f}±'
                              f'{n_included_stats[effect_type][1]:.1f}'
                              for effect_type in EFFECT_TYPES), fontsize=9)

    for ax, effect_type in zip(axes[1:], EFFECT_TYPES):
        all_results = results_by_effect[effect_type]
        group_pcts_per_mouse = defaultdict(list)
        for result in all_results:
            for group, pct in enumerate(result['group_pcts']):
                group_pcts_per_mouse[group].append(pct)

        means = [np.mean(group_pcts_per_mouse[group]) for group in range(len(GROUP_NAMES))]
        sems = [np.std(group_pcts_per_mouse[group]) / np.sqrt(len(group_pcts_per_mouse[group]))
                for group in range(len(GROUP_NAMES))]

        x_groups = np.arange(len(GROUP_NAMES))
        ax.bar(x_groups, means, yerr=sems, color=GROUP_COLORS, capsize=5,
               edgecolor='black', linewidth=1, zorder=1)
        for result in all_results:
            ax.plot(x_groups, result['group_pcts'], c='black', marker='o', markersize=4,
                    linewidth=0.8, zorder=2)

        ax.set_xticks(x_groups)
        ax.set_xticklabels(GROUP_NAMES, rotation=15)
        ax.set_ylabel('% of stable cells')
        ax.set_title(f'{reward} ({effect_type}): group distribution\n'
                     + ' | '.join(f'{GROUP_NAMES[group]}={means[group]:.1f}%'
                                  for group in range(len(GROUP_NAMES))), fontsize=9)

    fig.suptitle(f'{reward}: stability summary - % stable of responsive & group distribution',
                 fontsize=15)
    plt.tight_layout()

    plt.savefig(join(PATH, f'STABLEPCT_{reward}.svg'), dpi=200)
    plt.savefig(join(PATH, f'STABLEPCT_{reward}.jpg'), dpi=200)
    plt.close(fig)


def main():
    """Merge the control day cells of every opto mouse and draw the summary, for both rewards."""
    for reward in REWARDS:
        days_key = f'opto_{reward}_days'
        week_key = f'opto_{reward}_week'

        results_by_effect = {effect_type: [] for effect_type in EFFECT_TYPES}
        for mouse_dict in MICE:
            if week_key not in mouse_dict:
                continue
            mouse = Mouse(mouse_dict, mouse_dict[days_key], mouse_dict[week_key])
            results = LessStrictClassification(mouse, reward).run()
            for effect_type in EFFECT_TYPES:
                results_by_effect[effect_type].append(results[effect_type])

        plot_stability_summary(results_by_effect, reward)


if __name__ == '__main__':
    main()
