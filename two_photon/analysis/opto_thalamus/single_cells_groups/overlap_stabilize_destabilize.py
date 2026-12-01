"""Cells whose reward response was most stabilized or most destabilized by the light.

The effect of the opto day is measured against the mean of the two control days, once over
the trials right after the light starts and once over the trials after it ends. The strongest
cells of each side are taken from both windows, and the figure is how far the two overlap.
"""
import numpy as np
import matplotlib.pyplot as plt
from os.path import join
from scipy import stats

from core.config import *
from core.mouse import Mouse
from analysis.opto_thalamus.single_cells_groups.single_cells_analyzer import *

plt.rcParams['svg.fonttype'] = 'none'

MICE = OPTO_MICE
REWARDS = ('water', 'food')

PATH = join(RESULTS_PATH, 'opto_thalamus', 'single_cells')
CATEGORIES = ('stabilized', 'destabilized')
BAR_COLORS = ['lightsteelblue', 'lightsalmon', 'darkslateblue']

N_DAYS = 3  # the two control days and the opto day
TOP_FRACTION = 0.3  # the share of each category taken as its strongest cells

# A cell counts as responsive when its response differs from zero in the first or the last
# trials of a control day. The plain ends of the day are used here, and not the window the
# other single cells scripts use, because this script looks for the strongest effect and the
# ends are where the noise is lowest
RESP_WINDOW_TRIALS = 40
RESP_P_THRESHOLD = 0.05


class OverlapStabilizeDestabilize(SingleCellsAnalyzer):
    """The opto day effect of every cell of one mouse, against its own control days."""

    def __init__(self, mouse, reward, *args, **kwargs):
        super().__init__(mouse.week, reward, *args, **kwargs)
        self.mouse = mouse
        self.days = [day for day in mouse.days if day.name[-1] != 'b']

    @staticmethod
    def responsive_at_the_ends(day_responses):
        """The cells whose response differs from zero in the first or the last trials of one day."""
        responsive = np.zeros(len(day_responses), dtype=bool)

        for i, cell in enumerate(day_responses):
            cell = np.asarray(cell)
            for window in [cell[:RESP_WINDOW_TRIALS], cell[-RESP_WINDOW_TRIALS:]]:
                if len(window) >= 2 and np.std(window) > 0:
                    _, p = stats.ttest_1samp(window, popmean=0)
                    if p < RESP_P_THRESHOLD:
                        responsive[i] = True
                        break

        return responsive

    def collect_days(self):
        """The window means of every day, with the responsive cells of the control days."""
        if len(self.days) != N_DAYS:
            raise ValueError(f'{self.mouse.name}: expected {N_DAYS} days, got {len(self.days)}')

        all_day_data = np.load(
            join(self.week.data_dir_path, 'dict_mean_responses_per_trial.npy'),
            allow_pickle=True)[()]

        days_means, day_responsive = [], []
        for day_i, day in enumerate(self.days):
            day_responses = all_day_data[f'day{day_i + 1}_reward']
            days_means.append(self.window_means(day, day_responses))
            if day_i < N_DAYS - 1:
                day_responsive.append(self.responsive_at_the_ends(day_responses))

        return days_means, day_responsive

    def run(self):
        """The opto day delta of both windows, the control baseline, and the cells to keep."""
        days_means, day_responsive = self.collect_days()
        deltas = {effect_type: [np.array(day_means['start']) - np.array(day_means[effect_type])
                                for day_means in days_means]
                  for effect_type in EFFECT_TYPES}

        # The start window is the same for both effects, so one sign check covers them both
        starts = [np.sign(day_means['start']) for day_means in days_means]
        sign_consistent = (starts[0] == starts[1]) & (starts[1] == starts[2]) & (starts[0] != 0)

        print(f'finished {self.mouse.name}')
        return {
            'opto_delta': {effect_type: deltas[effect_type][2] for effect_type in EFFECT_TYPES},
            'baseline': {effect_type: (deltas[effect_type][0] + deltas[effect_type][1]) / 2
                         for effect_type in EFFECT_TYPES},
            'sign_consistent': sign_consistent,
            'responsive': day_responsive[0] | day_responsive[1],
        }


def categorize_cells(opto_delta, baseline_delta):
    """Whether the opto day moved every cell less than its control days did, or more.

    The sign is not weighed here, only the size of the change: a cell whose delta flipped
    from 0.6 to -0.5 still shrank, so it counts as stabilized.
    """
    category = np.full(len(opto_delta), 'destabilized', dtype=object)
    category[np.abs(opto_delta) < np.abs(baseline_delta)] = 'stabilized'
    return category


def rank_select(category_array, metric_array, category_name):
    """The strongest cells of one category, as indices into the pooled cells.

    The metric is how far the opto day delta of a cell falls from its own baseline delta,
    and not the size of the opto day delta itself, because a small baseline growing from
    0.1 to 0.4 is a larger change than a big one growing from 0.6 to 0.65. Stabilized cells
    are taken from the bottom of it, the ones that dropped furthest below their baseline,
    and destabilized cells from the top.
    """
    category_index = np.where(category_array == category_name)[0]
    n_selected = max(1, int(np.floor(TOP_FRACTION * len(category_index))))
    order = np.argsort(metric_array[category_index])

    if category_name == 'stabilized':
        return set(category_index[order[:n_selected]].tolist())
    return set(category_index[order[-n_selected:]].tolist())


def hypergeometric_overlap(set_a, set_b, n_total):
    """The overlap of two sets of cells, against the overlap of two random sets of their size."""
    overlap = len(set_a & set_b)
    expected = len(set_a) * len(set_b) / n_total
    p_value = stats.hypergeom.sf(overlap - 1, n_total, len(set_a), len(set_b))
    return overlap, expected, p_value


def plot_categorical_comparison(ax, set_a, set_b, n_total, label_a, label_b):
    """The size of two sets of cells and of their overlap, with the overlap expected by chance."""
    overlap, expected, p_value = hypergeometric_overlap(set_a, set_b, n_total)
    sizes = [len(set_a), len(set_b), overlap]
    x_bars = np.arange(len(sizes))

    ax.bar(x_bars, sizes, color=BAR_COLORS, edgecolor='black', linewidth=0.8)
    ax.axhline(expected, color='black', linestyle='--', linewidth=1,
               label=f'expected={expected:.1f}')
    ax.text(x_bars[2], overlap + max(sizes) * 0.03, f'p={p_value:.3g}',
            ha='center', va='bottom', fontsize=9)

    ax.set_xticks(x_bars)
    ax.set_xticklabels([label_a, label_b, 'overlap'], fontsize=7, rotation=15)
    ax.set_ylabel('n cells', fontsize=8)
    ax.legend(fontsize=6)


def plot_overlaps(all_results, reward):
    """One row per pair of categories, over the cells of every mouse together."""
    pooled = {key: {effect_type: np.concatenate([result[key][effect_type]
                                                 for result in all_results])
                    for effect_type in EFFECT_TYPES}
              for key in ['opto_delta', 'baseline']}
    responsive = np.concatenate([result['responsive'] for result in all_results])
    sign_consistent = np.concatenate([result['sign_consistent'] for result in all_results])

    n_cells_all = len(responsive)
    n_responsive = int(responsive.sum())
    kept = responsive & sign_consistent
    n_kept = int(kept.sum())

    selected = {}
    for effect_type in EFFECT_TYPES:
        opto_delta = pooled['opto_delta'][effect_type][kept]
        baseline = pooled['baseline'][effect_type][kept]
        category = categorize_cells(opto_delta, baseline)
        metric = np.abs(opto_delta) - np.abs(baseline)
        for category_name in CATEGORIES:
            selected[(effect_type, category_name)] = rank_select(category, metric, category_name)

    rows = [('short', 'stabilized', 'long', 'stabilized'),
            ('short', 'destabilized', 'long', 'destabilized'),
            ('short', 'destabilized', 'long', 'stabilized')]

    fig, axes = plt.subplots(len(rows), 1, figsize=(6, 3.6 * len(rows)))
    for ax, (effect_a, category_a, effect_b, category_b) in zip(axes, rows):
        plot_categorical_comparison(
            ax, selected[(effect_a, category_a)], selected[(effect_b, category_b)], n_kept,
            f'{effect_a}-{category_a}', f'{effect_b}-{category_b}')
        ax.set_title(f'{category_a} ({effect_a}) vs {category_b} ({effect_b})', fontsize=8)

    selected_sizes = ' | '.join(
        f'{effect_type}-{category_name} n={len(selected[(effect_type, category_name)])}'
        for effect_type in EFFECT_TYPES for category_name in CATEGORIES)
    fig.suptitle(f'{reward} - strongest {int(TOP_FRACTION * 100)}% of every category, '
                 f'excited and inhibited together\n'
                 f'responsive: {n_responsive}/{n_cells_all} '
                 f'({100 * n_responsive / n_cells_all:.1f}% of all cells)  |  '
                 f'responsive and same sign start: {n_kept}/{n_cells_all} '
                 f'({100 * n_kept / n_cells_all:.1f}% of all cells, '
                 f'{100 * n_kept / n_responsive:.1f}% of responsive)\n{selected_sizes}',
                 fontsize=9, wrap=True)
    plt.tight_layout(rect=[0, 0, 1, 0.88])

    plt.savefig(join(PATH, f'CATEGORY_{reward}_stabilized_vs_destabilized.jpg'))
    plt.close(fig)


def main():
    """Collect the cells of every opto mouse and draw the overlaps, for both rewards."""
    for reward in REWARDS:
        days_key = f'opto_{reward}_days'
        week_key = f'opto_{reward}_week'

        all_results = []
        for mouse_dict in MICE:
            if week_key not in mouse_dict:
                continue
            # YP83 had a problem towards the end of its opto water day, so it is left out here
            if mouse_dict == MOUSE_YP83 and reward == 'water':
                continue
            mouse = Mouse(mouse_dict, mouse_dict[days_key], mouse_dict[week_key])
            all_results.append(OverlapStabilizeDestabilize(mouse, reward).run())

        plot_overlaps(all_results, reward)


if __name__ == '__main__':
    main()
