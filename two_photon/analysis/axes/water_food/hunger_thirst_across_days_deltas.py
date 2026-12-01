"""Measure how far each day moves along the axis of the other day.

The delta of a day is the mean projection over its first frames minus the mean
over its last, with each day cut at the last trial used for its axis.

    hunger and thirst week  day 2 on the food axis (water_on_food) and day 4 on
                            the water axis (food_on_water). Day 4 is made of both
                            sessions: its start is session a (up to the last trial
                            used for the axis) and its end is the whole part of the
                            start of session b used for the axis.
    optogenetic weeks       day 1 on the day-2 axis and day 2 on the day-1 axis,
                            averaged per mouse, for the water and the food week.
                            On the food week each day is session a plus the start of
                            session b, as for day 4.

The four groups are compared pairwise (one-sided t-tests, Holm-Bonferroni
corrected) in one summary figure.
"""
import numpy as np
import matplotlib.pyplot as plt
from os.path import join
from itertools import combinations
from scipy.stats import ttest_rel, ttest_ind
from statsmodels.stats.multitest import multipletests

from core.config import *
from core.mouse import Mouse
from core.experiment_constants import ExperimentConstants
from analysis.axes.axes_analyzer import AxesAnalyzer

MICE = ALL_MICE

PATH = join(RESULTS_PATH, 'axes', 'water_food', 'axes_projections_across_days')
DICT_NAME = 'dot_products_dict.npy'
EDGE_FRACTION = 0.2  # start and end windows: 20% of the day's ITIs ...
MAX_EDGE_ITIS = 20  # ... but no more than 20 ITIs

plt.rcParams['svg.fonttype'] = 'none'


class BetweenDaysAxis(ExperimentConstants):
    """Deltas of two days of one mouse, each on the axis of the other day."""

    def __init__(self, mouse, dict_name, needs_week, *args, **kwargs):
        ExperimentConstants.__init__(self, *args, **kwargs)
        self.mouse = mouse
        self.days = mouse.days
        self.week = mouse.week
        self.needs_week = needs_week
        self.analyzer = AxesAnalyzer(mouse.sec_hz)
        self.iti_size = self.analyzer.iti_slice
        self.dict_path = join(self.week.data_dir_path, 'axes', f'{self.mouse.name}_{dict_name}')

    def find_delta(self, dot_product, end_part=None):
        """Return the mean of the first window minus the mean of the last.

        The window size is set by dot_product. If end_part is given (a food day),
        the end is the mean of the whole end_part instead of the last window of
        dot_product: the part of session b used for the axis.
        """
        perc = min(int((len(dot_product) / self.iti_size) * EDGE_FRACTION), MAX_EDGE_ITIS)
        chunk = perc * self.iti_size

        start = dot_product[:chunk]
        end = dot_product[-chunk:] if end_part is None else end_part
        delta = np.mean(start) - np.mean(end)
        return delta

    def find_b_session(self, day):
        """Return the session b that follows the session a of a food day, or None (water days have no b)."""
        names = [d.name for d in self.days]
        index = names.index(day.name)
        if index + 1 < len(self.days) and names[index + 1][-1] == 'b':
            return self.days[index + 1]
        return None

    def run(self):
        """Return the delta of the first day on the second axis, and of the second day on the first axis.

        A food day has a session a and a session b, each saved under its own name
        in the dictionary. Its delta runs from the start of a to the start of b
        used for the axis, up to the last axis trial of b. Water days have only
        one session.
        """
        products_dict = np.load(self.dict_path, allow_pickle=True)[()]
        if self.needs_week:
            relevant_days = [self.days[1], self.days[3]]
            keys = ['water', 'food']
        else:
            relevant_days = [day for day in self.days if day.name[-1] != 'b'][:2]
            keys = ['vector_1', 'vector_2']

        deltas = []
        for day in relevant_days:
            day_products = products_dict[day.name]
            length_day = self.analyzer.day_length(day_products)
            axes = [day_products[key][:length_day] for key in keys]

            ends = [None] * len(axes)
            day_b = self.find_b_session(day)
            if day_b is not None:
                dayb_products = products_dict[day_b.name]
                length_b = self.analyzer.day_length(dayb_products)
                ends = [dayb_products[key][:length_b] for key in keys]

            deltas.append([self.find_delta(axis, end) for axis, end in zip(axes, ends)])

        return deltas[0][1], deltas[1][0]


def pairwise_stats(all_conditions):
    """One-sided pairwise t-tests across the 4 groups, Holm-Bonferroni corrected together.

    Groups: 0 water_on_food, 1 food_on_water, 2 water, 3 food. Groups 0 and 1
    come from the same mice and are paired (ttest_rel); the other pairs use
    ttest_ind. The one-sided p is the two-sided p halved. Returns
    {(label_i, label_j): corrected p}.
    """
    labels = ['water_on_food', 'food_on_water', 'water', 'food']
    paired_pair = {('water_on_food', 'food_on_water')}

    pairs = list(combinations(range(4), 2))
    raw_pvals = []
    for i, j in pairs:
        li, lj = labels[i], labels[j]
        if (li, lj) in paired_pair or (lj, li) in paired_pair:
            _, p = ttest_rel(all_conditions[i], all_conditions[j])
        else:
            _, p = ttest_ind(all_conditions[i], all_conditions[j])
        raw_pvals.append(p / 2)

    _, corrected_pvals, _, _ = multipletests(raw_pvals, method='holm')

    print('One-sided pairwise (paired where same mice, independent otherwise), Holm-Bonferroni corrected:')
    p_lookup = {}
    for (i, j), p_raw, p_holm in zip(pairs, raw_pvals, corrected_pvals):
        print(f'  {labels[i]} vs {labels[j]}: raw p={p_raw:.3f}, holm p={p_holm:.3f}')
        p_lookup[(labels[i], labels[j])] = p_holm

    return p_lookup


def format_p(p):
    """Format a p-value for a plot title."""
    if np.isnan(p):
        return 'n/a'
    if p < 0.001:
        return 'p<0.001'
    return f'p={p:.3f}'


def summary_mice(water, food, day2_4):
    """Plot the mean delta of each group, with every mouse and the corrected p-values."""
    all_conditions = [
        [m[0] for m in day2_4], [m[1] for m in day2_4],
        [np.mean(m) for m in water], [np.mean(m) for m in food]]
    mean_conditions = [np.mean(c) for c in all_conditions]
    sem_conditions = [np.std(c) / np.sqrt(len(c)) for c in all_conditions]

    p_lookup = pairwise_stats(all_conditions)

    def fmt(a, b):
        p = p_lookup.get((a, b), p_lookup.get((b, a)))
        return format_p(p)

    title_p_values = (
        f'Holm-Bonferroni (one-sided): F vs F_on_W: {fmt("food", "food_on_water")}, '
        f'F vs W: {fmt("food", "water")}, '
        f'F vs W_on_F: {fmt("food", "water_on_food")}, \n'
        f'F_on_W vs W: {fmt("food_on_water", "water")}, '
        f'F_on_W vs W_on_F: {fmt("food_on_water", "water_on_food")}, '
        f'W vs W_on_F: {fmt("water", "water_on_food")}'
    )
    main_title = f'Axes deltas summary\n{title_p_values}'

    titles = ['day2', 'day4', 'water', 'food']
    titles_mean = [f'{titles[i]} {round(mean_conditions[i], 2)}' for i in range(4)]
    colors = ['darkblue', 'darkred', 'lightblue', 'lightcoral']

    plt.figure(figsize=[18, 18])
    plt.suptitle(main_title, fontsize=22)
    plt.bar(titles_mean, mean_conditions, color=colors,
            yerr=sem_conditions, capsize=10, error_kw={'elinewidth': 2, 'ecolor': 'black'})
    for i in range(len(titles)):
        for mouse in all_conditions[i]:
            plt.scatter(titles_mean[i], mouse, color='black', s=30)

    plt.ylim(0, 1)
    plt.xticks(fontsize=20)
    plt.yticks(fontsize=20)
    plt.savefig(join(PATH, 'summary_delta_mean.jpg'))
    plt.savefig(join(PATH, 'summary_delta_mean.svg'))
    plt.close()


def main():
    """Collect the deltas of the hunger and thirst week and of both optogenetic weeks, then plot the summary."""
    day2_4_deltas = []
    water_deltas = []
    food_deltas = []
    for mouse_p in MICE:
        if 'needs_week' in mouse_p.keys():
            mouse = Mouse(mouse_p, mouse_p['needs_days'], mouse_p['needs_week'])
            process = BetweenDaysAxis(mouse, dict_name=DICT_NAME, needs_week=True)
            day2_4_deltas.append(process.run())
            print(f'finished processing {mouse.name}')
    for mouse_p in MICE:
        if 'opto_water_week' in mouse_p.keys():
            mouse = Mouse(mouse_p, mouse_p['opto_water_days'], mouse_p['opto_water_week'])
            process = BetweenDaysAxis(mouse, dict_name=DICT_NAME, needs_week=False)
            water_deltas.append(process.run())
            print(f'finished processing {mouse.name}')
    for mouse_p in MICE:
        if 'opto_food_week' in mouse_p.keys():
            mouse = Mouse(mouse_p, mouse_p['opto_food_days'], mouse_p['opto_food_week'])
            process = BetweenDaysAxis(mouse, dict_name=DICT_NAME, needs_week=False)
            food_deltas.append(process.run())
            print(f'finished processing {mouse.name}')
    summary_mice(water_deltas, food_deltas, day2_4_deltas)


if __name__ == '__main__':
    main()
