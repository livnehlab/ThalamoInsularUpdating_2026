"""Shared helpers of the change in satiation scripts.

Each script gives, for every group, the mean response of each cell at the start
and at the end of the session, with the cells of all mice pooled. The
helpers here compare the groups two by two and plot the summary: the
start-end correlation and slope of every group with their standard errors,
and the Holm corrected p values of the group comparisons. Used by
satiation_main_groups.py (water and food) and satiation_prediction_errors.py
(water only).
"""
import numpy as np
import pandas as pd
from os.path import join
from itertools import combinations
import matplotlib.pyplot as plt
from scipy.stats import pearsonr, linregress, norm
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

MIN_CELLS = 5


def compare_correlations(g1, g2):
    """P value of the difference between two groups' start-end correlations, Fisher z-test."""
    r1, n1 = pearsonr(g1[0], g1[1])[0], len(g1[0])
    r2, n2 = pearsonr(g2[0], g2[1])[0], len(g2[0])
    z = (np.arctanh(r1) - np.arctanh(r2)) / np.sqrt(1 / (n1 - 3) + 1 / (n2 - 3))
    return 2 * (1 - norm.cdf(abs(z)))


def compare_slopes(g1, g2):
    """P value of the difference between two groups' start-end slopes, from the group interaction."""
    df = pd.DataFrame({
        'before': np.hstack([g1[0], g2[0]]),
        'after': np.hstack([g1[1], g2[1]]),
        'group': [0] * len(g1[0]) + [1] * len(g2[0])
    })
    model = smf.ols('after ~ before * group', data=df).fit()
    return model.pvalues['before:group']


def calculate_significance(groups, compare_fn):
    """Compare the groups two by two, Holm corrected."""
    pvals = [compare_fn(groups[a], groups[b]) for a, b in combinations(range(len(groups)), 2)]
    _, pvals_corrected, _, _ = multipletests(pvals, method='holm')
    return [round(p, 4) for p in pvals_corrected]


def pooled_stats(group):
    """Start-end correlation and slope of one group's pooled cells, each with its standard error."""
    x, y = group
    r = pearsonr(x, y)[0]
    fit = linregress(x, y)
    return r, np.sqrt((1 - r ** 2) / (len(x) - 2)), fit.slope, fit.stderr


def plot_summary(water_groups, food_groups, group_names, short_names, path, name):
    """Bar plot of every group's correlation and slope, with the group comparisons in the titles.

    Correlation is on the top row and slope on the bottom row, one column per day.
    food_groups can be None for a water-only summary, which gives a single column.
    """
    days = [['water', water_groups]]
    if food_groups is not None:
        days.append(['food', food_groups])
    n_days = len(days)

    pairs = [f'{a}-{b}' for a, b in combinations(short_names, 2)]
    panels = []
    for measure, compare_fn, value_index in [['Correlation', compare_correlations, 0], ['Slope', compare_slopes, 2]]:
        for day, groups in days:
            stats = [pooled_stats(group) for group in groups]
            p_values = calculate_significance(groups, compare_fn)
            title = f'{measure} {day}: ' + ', '.join(f'{pair}: {p}' for pair, p in zip(pairs, p_values))
            panels.append([title, [s[value_index] for s in stats], [s[value_index + 1] for s in stats]])

    # Shared y limits for each measure (the first n_days panels are correlation, the rest slope)
    y_limits = []
    for measure_panels in (panels[:n_days], panels[n_days:]):
        lows = [v - e for _, values, errors in measure_panels for v, e in zip(values, errors)]
        highs = [v + e for _, values, errors in measure_panels for v, e in zip(values, errors)]
        low, high = min(lows + [0]), max(highs + [0])  # include 0, since bars start there
        margin = 0.05 * (high - low)
        y_limits.append((low - margin, high + margin))

    plt.figure(figsize=[16 * n_days, 28])
    plt.suptitle('Summary satiation by groups', fontsize=24)

    for i, (title, values, errors) in enumerate(panels):
        plt.subplot(2, n_days, i + 1)
        plt.title(title, fontsize=24)
        plt.bar(group_names, values, yerr=errors, capsize=8, error_kw=dict(elinewidth=2, capthick=2))
        plt.ylim(y_limits[i // n_days])
        plt.xticks(fontsize=20)
        plt.yticks(fontsize=20)

    plt.savefig(join(path, f'{name}.jpg'))
    plt.savefig(join(path, f'{name}.svg'))
    plt.close()
