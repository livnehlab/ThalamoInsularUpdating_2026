"""Control for food satiation: how stable the food responses are at the end of a day.

Part of the satiation analyses. In the hunger / thirst experiment, correlates the
food responses of all cells between the ends of day 3 and day 4, and between each
of those ends and the start of day 4b. As a reference, in the food experiment with
optogenetic inhibition, it correlates the first trials of day 1 with those of day 2,
where the same food is given on both days. The summary figures compare these across
mice: paired t-tests with Holm correction within the hunger / thirst mice, and
independent t-tests against the separate group of opto mice.
"""
import numpy as np
from os.path import join
import matplotlib.pyplot as plt
from scipy.stats import ttest_rel, ttest_ind
from statsmodels.stats.multitest import multipletests

from core.config import *
from core.mouse import Mouse
from core.visualizer import Visualizer
from core.experiment_constants import ExperimentConstants

plt.rcParams['svg.fonttype'] = 'none'

MICE = ALL_MICE
DAYS = 'needs_days'
WEEK = 'needs_week'
OPTO_DAYS = 'opto_food_days'
OPTO_WEEK = 'opto_food_week'

PATH = join(RESULTS_PATH, 'satiation', 'control_food_end_of_day')
# Trials in a start or end window: the minimum for the needs mice, and the fixed window for the opto mice
WINDOW_TRIALS = 15


# ── helper ──────────────────────────────────────────────────────────────────

def _corrcoef(a, b):
    """Pearson correlation of two lists."""
    return np.corrcoef(a, b)[0, 1]


# ── per-mouse classes ────────────────────────────────────────────────────────

class EndOfDayFood(ExperimentConstants):
    """Hunger / thirst set: food responses at the end of day 3 and day 4 and the start of day 4b."""

    def __init__(self, mouse, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.mouse = mouse
        self.sec_hz = mouse.sec_hz
        self.dict_responses = join(mouse.week.data_dir_path, 'dict_mean_responses_per_trial.npy')
        self.visualizer = Visualizer(self.sec_hz)

    def _visualize(self, pairs, window):
        """Scatter each of the three comparisons across cells."""
        labels = [
            ['end day3', 'end day4'],
            ['end day3', 'start day4b'],
            ['end day4', 'start day4b'],
        ]
        plt.figure(figsize=(36, 6))
        plt.suptitle(f'{self.mouse.name} Correlations food satiation, n={window}', size=25)
        for i, (pair, lbl) in enumerate(zip(pairs, labels)):
            plt.subplot(1, 3, i + 1)
            self.visualizer.plot_scatter(
                pair, lbl, f'{lbl[0]} VS {lbl[1]}', include_slope=True)
        plt.tight_layout()
        plt.savefig(join(PATH, f'{self.mouse.name}_food_satiation_corr.jpg'))
        plt.close()

    def run(self):
        """Correlations and slopes of the three comparisons, or an empty list for an excluded mouse.

        The start and end windows are a third of the shorter of day 3 and day 4.
        """
        dr = np.load(self.dict_responses, allow_pickle=True)[()]

        d3 = dr['day_3']['food_reward']
        d4 = dr['day_4']['food_reward']
        d4b = dr['day_4b']['food_reward']

        n3, n4, n4b = len(d3[0]), len(d4[0]), len(d4b[0])
        window = min(n3, n4) // 3
        if window < WINDOW_TRIALS:
            print(f'{self.mouse.name}: excluded')
            return []

        def _seg(cells, n, start=True):
            """Mean response of every cell over the first or the last window trials."""
            if start:
                return [np.mean(c[:window]) for c in cells]
            return [np.mean(c[n - window: n]) for c in cells]

        d3e = _seg(d3, n3, False)
        d4e = _seg(d4, n4, False)
        d4bs = _seg(d4b, n4b, True)

        pairs = [
            [d3e, d4e],
            [d3e, d4bs],
            [d4e, d4bs],
        ]

        correlations = [_corrcoef(p[0], p[1]) for p in pairs]
        slopes = [np.polyfit(p[0], p[1], 1)[0] for p in pairs]

        self._visualize(pairs, window)
        return correlations, slopes


class IdenticalFood(ExperimentConstants):
    """Opto set: first WINDOW_TRIALS trials of day1 vs day2 (food only)."""

    def __init__(self, mouse, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.mouse = mouse
        self.sec_hz = mouse.sec_hz
        self.week = mouse.week
        self.visualizer = Visualizer(self.sec_hz)

    def _get_day_responses(self, day_responses):
        """Mean response of every cell over the first WINDOW_TRIALS trials."""
        return [np.mean(cell[:WINDOW_TRIALS]) for cell in day_responses]

    def _visualize(self, day1, day2):
        """Scatter day 1 against day 2 across cells."""
        plt.figure(figsize=(8, 8))
        plt.suptitle(f'{self.mouse.name} identical food (first {WINDOW_TRIALS} trials)', size=18)
        self.visualizer.plot_scatter(
            [day1, day2], ['day1', 'day2'], 'day1 VS day2', include_slope=True)
        plt.tight_layout()
        plt.savefig(join(PATH, f'{self.mouse.name}_identical_food.jpg'))
        plt.close()

    def run(self):
        """Correlation and slope of day 1 against day 2."""
        dr = np.load(
            join(self.week.data_dir_path, 'dict_mean_responses_per_trial.npy'),
            allow_pickle=True)[()]

        day1 = self._get_day_responses(dr['day1_reward'])
        day2 = self._get_day_responses(dr['day2_reward'])

        self._visualize(day1, day2)
        corr = _corrcoef(day1, day2)
        slope = np.polyfit(day1, day2, 1)[0]
        return corr, slope


# ── summary figure ────────────────────────────────────────────────────────────

def summary_barplots(main_mice, opto_mice, path=PATH):
    """Summary figures across mice, one for the correlations and one for the slopes.

    Each figure shows the cross-day comparisons of the hunger / thirst mice, with lines
    connecting the same mouse, next to the independent group of opto mice.
    """
    all_corr = np.array([m[0] for m in main_mice])
    all_slope = np.array([m[1] for m in main_mice])
    opto_corr = np.array([m[0] for m in opto_mice])
    opto_slope = np.array([m[1] for m in opto_mice])

    bp2_labels = ['end d3 vs\nend d4', 'end d3 vs\nstart d4b', 'end d4 vs\nstart d4b']
    bp3_label = f'day1 vs day2\n(first {WINDOW_TRIALS})'

    color = '#4C72B0'
    color3 = '#DD8452'

    for metric_label, main_data, opto_data, fname in [
        ('Pearson r', all_corr, opto_corr, 'summary_correlations'),
        ('Slope', all_slope, opto_slope, 'summary_slopes'),
    ]:
        fig, ax2 = plt.subplots(figsize=(7, 6))
        fig.suptitle(f'Summary across mice — {metric_label}', fontsize=15)

        # ── cross-day endpoints (lines) + independent opto dots ──
        data2 = main_data
        means2 = data2.mean(axis=0)
        sems2 = data2.std(axis=0) / np.sqrt(data2.shape[0])
        x2 = np.arange(len(bp2_labels))

        opto_mean = opto_data.mean()
        opto_sem = opto_data.std() / np.sqrt(len(opto_data))
        x3 = np.array([len(bp2_labels) + 1])

        ax2.bar(x2, means2, width=0.5, color=color, alpha=0.85,
                zorder=2, edgecolor='white', linewidth=0.8)
        ax2.errorbar(x2, means2, yerr=sems2, fmt='none',
                     color='black', capsize=5, linewidth=1.5, zorder=3)

        for mouse_vals in data2:
            ax2.plot(x2, mouse_vals, color='gray', alpha=0.4, linewidth=1, zorder=4)
            ax2.scatter(x2, mouse_vals, color='gray', alpha=0.6, s=20, zorder=5)

        ax2.bar(x3, [opto_mean], width=0.5, color=color3, alpha=0.85,
                zorder=2, edgecolor='white', linewidth=0.8)
        ax2.errorbar(x3, [opto_mean], yerr=[opto_sem], fmt='none',
                     color='black', capsize=5, linewidth=1.5, zorder=3)

        for val in opto_data:
            ax2.scatter(x3, [val], color=color3, alpha=0.6, s=20, zorder=5)

        ax2.set_xticks(np.append(x2, x3))
        ax2.set_xticklabels(bp2_labels + [bp3_label], fontsize=11)
        ax2.set_ylabel(metric_label, fontsize=12)
        ax2.axhline(0, color='black', linewidth=0.8, linestyle='--', alpha=0.5)
        ax2.spines[['top', 'right']].set_visible(False)
        ax2.axvline(x=(x2[-1] + x3[0]) / 2, color='gray',
                    linewidth=0.8, linestyle=':', alpha=0.6)

        # Holm-Bonferroni corrected (family of 3, paired comparisons only)
        raw2 = [
            ttest_rel(data2[:, 0], data2[:, 1])[1],
            ttest_rel(data2[:, 0], data2[:, 2])[1],
            ttest_rel(data2[:, 1], data2[:, 2])[1],
        ]
        _, p2_holm, _, _ = multipletests(raw2, method='holm')
        p_ab2, p_ac2, p_bc2 = p2_holm

        # Independent comparisons vs opto — exploratory, not corrected
        _, p_ad2 = ttest_ind(data2[:, 0], opto_data)
        _, p_bd2 = ttest_ind(data2[:, 1], opto_data)
        _, p_cd2 = ttest_ind(data2[:, 2], opto_data)

        ax2.set_title(
            f'Cross-day endpoints & identical food\n'
            f'a vs b: p_holm={p_ab2:.3f}  |  a vs c: p_holm={p_ac2:.3f}  |  b vs c: p_holm={p_bc2:.3f}\n'
            f'a vs d: p={p_ad2:.3f}  |  b vs d: p={p_bd2:.3f}  |  c vs d: p={p_cd2:.3f}',
            fontsize=10)

        plt.tight_layout()
        plt.savefig(join(path, f'{fname}.jpg'), dpi=150)
        plt.savefig(join(path, f'{fname}.svg'))
        plt.close()


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    """Analyse the hunger / thirst mice and the opto food mice, then plot the summary."""
    # --- hunger / thirst set (days 3, 4 and 4b) ---
    main_mice = []
    for mouse_dict in MICE:
        if WEEK in mouse_dict:
            mouse = Mouse(mouse_dict, mouse_dict[DAYS], mouse_dict[WEEK])
            results = EndOfDayFood(mouse).run()
            if results:
                main_mice.append(results)
            print(f'finished {mouse.name}')

    # --- opto/identical-food set ---
    opto_mice = []
    for mouse_dict in OPTO_MICE:
        if OPTO_WEEK in mouse_dict:
            mouse = Mouse(mouse_dict, mouse_dict[OPTO_DAYS], mouse_dict[OPTO_WEEK])
            results = IdenticalFood(mouse).run()
            if results:
                opto_mice.append(results)
            print(f'finished {mouse.name} identical_food')

    summary_barplots(main_mice, opto_mice)


if __name__ == '__main__':
    main()
