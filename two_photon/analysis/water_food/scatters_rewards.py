"""Correlations between the reward responses of different days of the needs week.

Sits in water_food/, and reads dict_mean_responses.npy, built in
mean_responses_dict/. Per mouse it scatters the response of every cell on one day
against another and keeps the correlation and the slope of each pair; over mice it
summarises those into bar plots, with a paired t-test corrected by Holm-Bonferroni.
"""
import numpy as np
import pandas as pd
from os.path import join
import matplotlib.pyplot as plt
from scipy.stats import ttest_rel
from statsmodels.stats.multitest import multipletests

from core.config import *
from core.mouse import Mouse
from core.visualizer import Visualizer

MICE = ALL_MICE
WEEK = 'needs_week'
DAYS = 'needs_days'

# Keeps the text of the saved svg editable instead of flattening it into paths
plt.rcParams['svg.fonttype'] = 'none'

# Panels of the scatter figure, one per correlation
N_SCATTERS = 4

PATH = join(RESULTS_PATH, 'water_food', 'correlations')


class ScattersRewards:
    """The reward responses of one mouse, correlated between days."""

    def __init__(self, mouse):
        self.mouse = mouse
        self.sec_hz = mouse.sec_hz
        self.responses_path = join(mouse.week.data_dir_path, 'dict_mean_responses.npy')
        self.visualizer = Visualizer(self.sec_hz)

    def visualize(self, correlation_pairs, correlation_names, labels_names):
        """Draw and save the scatter of every pair of days of one mouse."""
        suptitle = f'{self.mouse.name} rewards - correlations water-food'
        name = f'{self.mouse.name}_correlation_reward_water_food.svg'

        plt.figure(figsize=(21, 21))
        plt.suptitle(suptitle, size=25)
        for i in range(N_SCATTERS):
            plt.subplot(2, 2, i + 1)
            self.visualizer.plot_scatter(correlation_pairs[i], labels_names[i], correlation_names[i])
        plt.savefig(join(PATH, name))
        plt.close()

    def run(self):
        """The correlation and the slope of every pair of days, after the scatters."""
        dict_r = np.load(self.responses_path, allow_pickle=True)[()]

        correlation_names = ['water_1_2', 'food_3_4', 'water_food_1', 'water2_food_4']
        labels_names = [['water_1', 'water_2'], ['food_3', 'food_4'], ['water_1', 'food_1'], ['water_2', 'food_4']]
        correlations_pairs = [
            [dict_r['day_1']['water_reward'], dict_r['day_2']['water_reward']],
            [dict_r['day_3']['food_reward'], dict_r['day_4']['food_reward']],
            [dict_r['day_1']['water_reward'], dict_r['day_1']['food_reward']],
            [dict_r['day_2']['water_reward'], dict_r['day_4']['food_reward']]]

        filtered_pairs = []
        for pair in correlations_pairs:
            if len(pair[0]) == 0 or len(pair[1]) == 0:
                filtered_pairs.append([[], []])
                continue
            outliers = [i for i in range(len(pair[0])) if abs(pair[0][i]) > 1 or abs(pair[1][i]) > 1]
            filtered_day1 = [pair[0][i] for i in range(len(pair[0])) if i not in outliers]
            filtered_day2 = [pair[1][i] for i in range(len(pair[1])) if i not in outliers]
            filtered_pairs.append([filtered_day1, filtered_day2])

        all_correlations = [np.corrcoef(pair[0], pair[1])[0, 1] if len(pair[0]) and len(pair[1]) else np.nan
                            for pair in filtered_pairs]
        all_slopes = [np.polyfit(pair[0], pair[1], 1)[0] if len(pair[0]) and len(pair[1]) else np.nan
                      for pair in filtered_pairs]

        self.visualize(filtered_pairs, correlation_names, labels_names)

        print(f'finished figures creation for {self.mouse.name}')
        return all_correlations, all_slopes


def sem(vals):
    """The standard error of the mean, over the values that are not nan."""
    arr = np.array(vals, dtype=float)
    return np.nanstd(arr) / np.sqrt(np.sum(~np.isnan(arr)))


def format_p(p):
    """One p value, as it is written into the title of a panel."""
    if np.isnan(p):
        return 'n/a'
    if p < 0.001:
        return 'p<0.001'
    return f'p={p:.3f}'


def paired_holm_pvalues(complete_subjects, condition_names):
    """The corrected p value of every pair of conditions, both ways round.

    Every pair is a one-tailed paired t-test over the mice that have a score in all the
    conditions, corrected together by Holm-Bonferroni.
    """
    pairs = [(a, b) for i, a in enumerate(condition_names) for b in condition_names[i + 1:]]
    raw_p, valid_pairs = [], []
    subj_complete = complete_subjects['subject'].unique()
    for (a, b) in pairs:
        vals_a = [complete_subjects.loc[(complete_subjects['subject'] == s) &
                                        (complete_subjects['Condition'] == a), 'Score'].values[0]
                  for s in subj_complete]
        vals_b = [complete_subjects.loc[(complete_subjects['subject'] == s) &
                                        (complete_subjects['Condition'] == b), 'Score'].values[0]
                  for s in subj_complete]
        if len(vals_a) >= 2:
            _, p = ttest_rel(vals_a, vals_b)
            raw_p.append(p / 2)
            valid_pairs.append((a, b))

    p_lookup = {}
    if raw_p:
        _, corrected_p, _, _ = multipletests(raw_p, method='holm')
        for (a, b), p in zip(valid_pairs, corrected_p):
            p_lookup[(a, b)] = p
            p_lookup[(b, a)] = p
    return p_lookup


def barplot_config(responses, conditions, x_labels, colors, title):
    """Draw one bar panel of the water-food summary, a bar per condition."""
    mice_by_condition = [[m[c] for m in responses] for c in range(len(responses[0]))]
    mice_names = [str(i) for i in range(1, len(responses) + 1)]
    mice_df = pd.DataFrame({
        'subject': mice_names,
        'Water': mice_by_condition[0],
        'Food': mice_by_condition[1],
        conditions[0]: mice_by_condition[2],
        conditions[1]: mice_by_condition[3]})
    data_long = pd.melt(mice_df, id_vars=['subject'], value_vars=['Water', 'Food', conditions[0], conditions[1]],
                        var_name='Condition', value_name='Score')

    complete_subjects = data_long.groupby('subject').filter(lambda x: x['Score'].notna().all())

    condition_names = ['Water', 'Food', conditions[0], conditions[1]]
    p_lookup = paired_holm_pvalues(complete_subjects, condition_names)

    p_str = ', '.join(f'{a[:1]}-{b[:1]}: {format_p(p_lookup[(a, b)])}'
                      for i, a in enumerate(condition_names) for b in condition_names[i + 1:])

    mice_mean = [np.nanmean(m) for m in mice_by_condition]
    mice_sem = [sem(m) for m in mice_by_condition]
    plt.title(f'{title} (Holm-Bonferroni)\n{p_str}', size=16)
    plt.bar(x_labels, mice_mean, color=colors,
            yerr=mice_sem, capsize=5, error_kw={'elinewidth': 2, 'ecolor': 'black'})
    for m in responses:
        plt.plot(x_labels, m, c='gray', alpha=0.3)
    plt.xticks(fontsize=25)
    plt.yticks([0, 0.5, 1], fontsize=20)


def create_bar_plots(all_correlations, all_slopes):
    """Draw and save the summary of the water-food analysis, over all the mice."""
    conditions = ['Day1', 'Both']
    x_labels = ['water_1_2', 'food_3_4', 'water_food_1', 'water2_food_4']
    suptitle = 'Rewards responses - correlation summary water-food'
    name = 'summary_correlation_reward_water_food.svg'
    colors = ['darkblue', 'darkred', 'orchid', 'purple']

    plt.figure(figsize=(30, 21))
    plt.suptitle(suptitle, size=30)

    plt.subplot(1, 2, 1)
    barplot_config(all_correlations, conditions, x_labels, colors, 'correlations')
    plt.subplot(1, 2, 2)
    barplot_config(all_slopes, conditions, x_labels, colors, 'slopes')

    plt.savefig(join(PATH, name))
    plt.savefig(join(PATH, name.replace('.svg', '.jpg')))
    plt.close()


def main():
    """Correlate the reward responses of every mouse, and summarise them."""
    all_correlations = []
    all_slopes = []
    for mouse_dict in MICE:
        if WEEK in mouse_dict:
            mouse = Mouse(mouse_dict, mouse_dict[DAYS], mouse_dict[WEEK])
            processor = ScattersRewards(mouse)
            corr, slope = processor.run()
            all_correlations.append(corr)
            all_slopes.append(slope)
    create_bar_plots(all_correlations, all_slopes)


if __name__ == '__main__':
    main()