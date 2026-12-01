"""Compare pairs of axes by the correlation between them.

Three groups of mice, each giving one pair of axes per mouse:

    day2_4  hunger and thirst week: the water axis (day 2) against the food
            axis (day 4).
    water   water optogenetic week: the day-1 axis against the day-2 axis.
    food    food optogenetic week: the day-1 axis against the day-2 axis.

Hypothesis (directional): axes of different needs (day2_4) are less aligned
than axes of the same reward on two days, so day2_4 has a lower correlation
than both the water and the food groups. All three comparisons, including water
vs. food, use one-sided Student t-tests (the two-sided p halved), and the p-values
are Holm-Bonferroni corrected.

Reads the axes from 'axes_vector_neutral.npy' in the 'axes' folder of each week.
"""
import numpy as np
import matplotlib.pyplot as plt
from os.path import join
from scipy.stats import ttest_ind
from statsmodels.stats.multitest import multipletests

from core.config import *
from core.mouse import Mouse
from core.experiment_constants import ExperimentConstants

MICE = ALL_MICE

PATH = join(RESULTS_PATH, 'axes', 'water_food', 'angle')

plt.rcParams['svg.fonttype'] = 'none'


class CheckOrthogonal(ExperimentConstants):
    """Correlation between two axes of one mouse."""

    def __init__(self, mouse, needs_week, *args, **kwargs):
        ExperimentConstants.__init__(self, *args, **kwargs)
        self.mouse = mouse
        self.days = self.mouse.days
        self.needs_week = needs_week
        self.week_data_path = mouse.week.data_dir_path

    def run(self):
        """Return the correlation between the two axes of the week."""
        vectors_dict = np.load(join(self.week_data_path, 'axes', 'axes_vector_neutral.npy'),
                               allow_pickle=True)[()]

        if self.needs_week:
            axis1 = vectors_dict[self.days[1].name]
            axis2 = vectors_dict[self.days[3].name]
        else:
            relevant_days = [day for day in self.days if day.name[-1] != 'b'][:2]
            axis1 = vectors_dict[relevant_days[0].name]
            axis2 = vectors_dict[relevant_days[1].name]

        return np.corrcoef(axis1['sub'], axis2['sub'])[0][1]


def calculate_stats(responses):
    """One-sided Student t-tests between the three groups, Holm-Bonferroni corrected.

    day2_4 is expected to be lower than food and water.

    Returns p-values in the order: both-food, both-water, food-water.
    """
    water, food, day2_4 = responses

    p_b_f = ttest_ind(day2_4, food)[1] / 2
    p_b_w = ttest_ind(day2_4, water)[1] / 2
    p_f_w = ttest_ind(food, water)[1] / 2

    _, corrected, _, _ = multipletests([p_b_f, p_b_w, p_f_w], method='holm')
    return tuple(corrected)


def format_p(p):
    """Format a p-value for a plot title."""
    if np.isnan(p):
        return 'n/a'
    if p < 0.001:
        return 'p<0.001'
    return f'p={p:.3f}'


def sem(values):
    """Standard error of the mean."""
    return np.std(values) / np.sqrt(len(values))


def plot_panel(values_per_group, labels, colors, title, p_b_f, p_b_w, p_f_w):
    """Bar plot: group means with SEM, a dot per mouse, corrected p-values in the title."""
    plt.title(f'{title}\nHolm-Bonferroni (Student, one-sided): \n'
              f'f-w: {format_p(p_f_w)}, b-w: {format_p(p_b_w)}, b-f: {format_p(p_b_f)}',
              fontsize=20)
    plt.bar(labels, [np.mean(g) for g in values_per_group], color=colors,
            yerr=[sem(g) for g in values_per_group], capsize=10,
            error_kw={'elinewidth': 2, 'ecolor': 'black'})
    for label, group in zip(labels, values_per_group):
        plt.scatter([label] * len(group), group, color='black', s=10)


def summary_mice(water, food, day2_4):
    """Plot the mean correlation of each group, with every mouse and the corrected p-values."""
    all_conditions_corr = [water, food, day2_4]
    corr_p = calculate_stats(all_conditions_corr)

    labels = ['water', 'food', 'day2_4']
    colors = ['royalblue', 'lightcoral', 'mediumseagreen']

    plt.figure(figsize=[11, 21])
    plt.suptitle('Orthogonalization summary', fontsize=26)

    plot_panel(all_conditions_corr, labels, colors, 'Correlation', *corr_p)

    plt.savefig(join(PATH, 'summary_orthogonalization.svg'))
    plt.savefig(join(PATH, 'summary_orthogonalization.jpg'))
    plt.close()


def collect_group(week_key, days_key, needs_week):
    """Correlation for every mouse that has the given week."""
    results = []
    for mouse_p in MICE:
        if week_key in mouse_p.keys():
            mouse = Mouse(mouse_p, mouse_p[days_key], mouse_p[week_key])
            results.append(CheckOrthogonal(mouse, needs_week=needs_week).run())
            print(f'finished processing {mouse.name}')
    return results


def main():
    """Collect the correlation of every mouse in each group, then plot the summary."""
    day2_4 = collect_group('needs_week', 'needs_days', needs_week=True)
    water = collect_group('opto_water_week', 'opto_water_days', needs_week=False)
    food = collect_group('opto_food_week', 'opto_food_days', needs_week=False)
    summary_mice(water, food, day2_4)


if __name__ == '__main__':
    main()
