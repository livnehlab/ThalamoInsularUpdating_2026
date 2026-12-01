"""Correlation of the food reward responses between days of the needs week.

Sits in water_food/, and reads dict_mean_responses.npy, built in
mean_responses_dict/. Per mouse it correlates the food response of every cell on
day 3 with day 4, and on day 3 with day 1; over mice it compares the two in one
bar plot, with a paired t-test.
"""
import numpy as np
from os.path import join
import matplotlib.pyplot as plt
from scipy.stats import ttest_rel

from core.config import *
from core.mouse import Mouse

MICE = ALL_MICE
WEEK = 'needs_week'
DAYS = 'needs_days'

# Keeps the text of the saved svg editable instead of flattening it into paths
plt.rcParams['svg.fonttype'] = 'none'

PATH = join(RESULTS_PATH, 'water_food', 'correlations', 'by_reward')


def food_correlations(mouse):
    """The correlation of the food responses of one mouse, day 3 vs 4 and day 3 vs 1."""
    dict_r = np.load(join(mouse.week.data_dir_path, 'dict_mean_responses.npy'), allow_pickle=True)[()]
    pairs = [[dict_r['day_3']['food_reward'], dict_r['day_4']['food_reward']],
             [dict_r['day_3']['food_reward'], dict_r['day_1']['food_reward']]]

    correlations = []
    for pair in pairs:
        if len(pair[0]) == 0 or len(pair[1]) == 0:
            correlations.append(np.nan)
            continue
        outliers = [i for i in range(len(pair[0])) if abs(pair[0][i]) > 1 or abs(pair[1][i]) > 1]
        filtered_day_a = [pair[0][i] for i in range(len(pair[0])) if i not in outliers]
        filtered_day_b = [pair[1][i] for i in range(len(pair[1])) if i not in outliers]
        correlations.append(np.corrcoef(filtered_day_a, filtered_day_b)[0, 1])

    print(f'finished {mouse.name}')
    return correlations


def sem(vals):
    """The standard error of the mean."""
    arr = np.array(vals, dtype=float)
    return np.std(arr) / np.sqrt(len(arr))


def format_p(p):
    """One p value, as it is written into the title."""
    if p < 0.001:
        return 'p<0.001'
    return f'p={p:.3f}'


def create_bar_plot(all_correlations):
    """Draw and save the food 3-4 vs 1-3 correlations, over all the mice."""
    complete = [m for m in all_correlations if not np.isnan(m[0]) and not np.isnan(m[1])]
    food_3_4 = [m[0] for m in complete]
    food_1_3 = [m[1] for m in complete]

    _, p = ttest_rel(food_3_4, food_1_3)

    x_labels = ['food_3_4', 'food_1_3']
    name = 'summary_correlation_reward_food_3_4_vs_1_3.jpg'

    plt.figure(figsize=(12, 14))
    plt.title(f'Food reward responses - correlation\npaired t-test: {format_p(p)}', size=20)
    plt.bar(x_labels, [np.mean(food_3_4), np.mean(food_1_3)], color=['darkred', 'red'],
            yerr=[sem(food_3_4), sem(food_1_3)], capsize=5, error_kw={'elinewidth': 2, 'ecolor': 'black'})
    for mouse in complete:
        plt.plot(x_labels, mouse, c='gray', alpha=0.3)
    plt.xticks(fontsize=25)
    plt.yticks(fontsize=20)

    plt.savefig(join(PATH, name))
    plt.close()


def main():
    """Correlate the food responses of every mouse, and summarise them."""
    all_correlations = []
    for mouse_dict in MICE:
        if WEEK in mouse_dict:
            mouse = Mouse(mouse_dict, mouse_dict[DAYS], mouse_dict[WEEK])
            all_correlations.append(food_correlations(mouse))
    create_bar_plot(all_correlations)


if __name__ == '__main__':
    main()