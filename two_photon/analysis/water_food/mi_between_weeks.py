"""Modulation index between two days, compared across the water, food and mix weeks.

Sits in water_food/, and reads dict_mean_responses.npy from each week folder. Per
mouse it compares the response of every cell on two days of one week, through the
modulation index, and draws the result. Over mice it compares the
three weeks on how spread the index is and how many cells flip sign. Takes the first 30 trials of each day.
"""
import numpy as np
import pandas as pd
from os.path import join
import matplotlib.pyplot as plt
from itertools import combinations
from scipy.stats import ttest_ind
from statsmodels.stats.multitest import multipletests

from core.config import *
from core.mouse import Mouse
from core.visualizer import Visualizer

MICE = ALL_MICE
WEEK_MIX = 'needs_week'
DAYS_MIX = 'needs_days'
WEEK_TYPE_WATER = 'opto_water_week'
WEEK_TYPE_FOOD = 'opto_food_week'
DAYS_WATER = 'opto_water_days'
DAYS_FOOD = 'opto_food_days'

PATH = join(RESULTS_PATH, 'water_food', 'modulation_index', 'between_weeks', 'reward')

N_BINS = 10
THRESH_MI = 0.7  # below this modulation index, a cell responds similarly to both conditions
OPPOSITE_RATIO = 1.5  # one of two opposite responses this many times larger than the other turns the smaller to 0


class ModulationIndexBetween:
    """The modulation index between two days of one week, for one mouse."""

    def __init__(self, mouse, reward):
        self.mouse = mouse
        self.week = self.mouse.week
        self.sec_hz = mouse.sec_hz
        self.reward = reward
        self.visualizer = Visualizer(self.sec_hz)

    def visualize(self, values):
        """Draw and save the figure of one mouse, and return what the summary needs.

        values is what modulation_index returns: the pair of responses, the indexes,
        and the percentages of similar and of opposite cells.
        """
        dict_visualization = {
            'water': ['Water week', ['water_1', 'water_2'], 'darkblue'],
            'food': ['Food week', ['food_3', 'food_4'], 'darkred'],
            'water-food': ['Water-food week', ['water_2', 'food_4'], 'gold']
        }

        title, labels, color = dict_visualization[self.reward]
        std = np.std(values[1])

        plt.figure(figsize=(21, 21))
        plt.suptitle(f'{self.mouse.name} {title} std: {round(std, 2)}', size=30)

        plt.subplot(2, 1, 1)
        self.visualizer.plot_scatter(
            values[0], labels, 'Corr', additional_title=f'\nPerc similar: {round(values[2], 2)}')

        plt.subplot(2, 2, 3)
        plt.title('opposite values', size=25)
        plt.bar(['opposite_sign'], [values[3]], color=[color])

        plt.subplot(2, 2, 4)
        percentages = self.visualizer.plot_histogram_percentages(
            values[1], self.reward, color, None, len(values[0][0]), n_bins=N_BINS)
        plt.savefig(join(PATH, f'{self.reward}_{self.mouse.name}.jpg'))
        plt.close()
        return percentages, values[3], std

    def modulation_index(self, response1, response2):
        """Compare the response of every cell to two conditions.

        The index runs from -1 to 1 and says which of the two conditions the cell
        preferred. A cell responding in opposite directions to the two is left out
        of the index, unless one of its responses is at least OPPOSITE_RATIO times
        smaller than the other, in which case that response is treated as no
        response.

        Returns the raw responses, the indexes themselves, and the percentage of
        all cells that were similar between the conditions and that were opposite.
        """
        values1, values2, modulation_indexes, opposite_cells = [], [], [], []
        perc_opposite, perc_similar = None, None
        if len(response1) > 0 and len(response2) > 0:
            for cell in range(len(response1)):
                value1 = response1[cell]
                value2 = response2[cell]
                values1.append(value1)
                values2.append(value2)

                if value1 * value2 < 0:
                    if abs(value1 / value2) >= OPPOSITE_RATIO:
                        value2 = 0
                    elif abs(value2 / value1) >= OPPOSITE_RATIO:
                        value1 = 0
                    if value1 != 0 and value2 != 0:
                        opposite_cells.append(cell)
                        continue
                modulation_indexes.append((value1 - value2) / (value1 + value2))

            perc_opposite = len(opposite_cells) / len(response1) * 100
            perc_similar = len([index for index in modulation_indexes
                                if abs(index) < THRESH_MI]) / len(response1) * 100
        return [values1, values2], modulation_indexes, perc_similar, perc_opposite

    def run(self):
        """The modulation index of this mouse's week, drawn and summarised."""
        dict_responses = np.load(join(self.week.data_dir_path, 'dict_mean_responses.npy'), allow_pickle=True)[()]

        if self.reward == 'water-food':
            day1 = dict_responses['day_2']['water_reward']
            day2 = dict_responses['day_4']['food_reward']
        else:
            day1 = dict_responses['day_1']['reward']
            day2 = dict_responses['day_2']['reward']

        values = self.modulation_index(day1, day2)
        all_hist, opposite, std_values = self.visualize(values)

        return all_hist, opposite, std_values


def calculate_stats(values):
    """The Holm corrected p value of every pair of weeks.

    An independent t-test, since a mouse can be in one week and missing from another.
    """
    labels = ['water', 'food', 'mix']
    pairs = list(combinations(range(3), 2))
    raw_pvals = [ttest_ind(values[i], values[j])[1] / 2 for i, j in pairs]
    _, corrected_pvals, _, _ = multipletests(raw_pvals, method='holm')

    p_lookup = {}
    for (i, j), p in zip(pairs, corrected_pvals):
        p_lookup[(labels[i], labels[j])] = p
    return p_lookup


def format_p(p):
    """One p value, as it is written into the title of a panel."""
    if np.isnan(p):
        return 'n/a'
    if p < 0.001:
        return 'p<0.001'
    return f'p={p:.3f}'


def summary_mice(water, food, mix):
    """Draw and save the summary over mice of the three weeks."""
    mean_hist = [np.array(pd.DataFrame([m[0] for m in response]).mean(axis=0)) for response in [water, food, mix]]
    std_hist = [np.array(pd.DataFrame([m[0] for m in response]).std(axis=0, ddof=0) / np.sqrt(len(response)))
                for response in [water, food, mix]]

    opposite_values = [[m[1] for m in mouse] for mouse in [water, food, mix]]
    barplot_opposite = [np.mean(d) for d in opposite_values]
    barplot_opposite_err = [np.std(d) / np.sqrt(len(d)) for d in opposite_values]  # SEM

    std_values = [[m[2] for m in trial_type] for trial_type in [water, food, mix]]
    barplot_std = [np.mean(d) for d in std_values]
    barplot_std_err = [np.std(d) / np.sqrt(len(d)) for d in std_values]  # SEM

    opp_p = calculate_stats(opposite_values)
    std_p = calculate_stats(std_values)

    x_labels = ['water', 'food', 'water-food']
    colors = ['darkblue', 'darkred', 'gold']

    plt.figure(figsize=(21, 21))
    plt.suptitle('Significant cells similarity and correlation', size=30)

    plt.subplot(2, 2, 1)
    plt.title(
        f'STD values (Holm): \nw-f: {format_p(std_p[("water", "food")])}, '
        f'w-mix: {format_p(std_p[("water", "mix")])}, f-mix: {format_p(std_p[("food", "mix")])}', size=25)

    plt.bar(x_labels, barplot_std, color=colors,
            yerr=barplot_std_err, capsize=10, error_kw={'elinewidth': 2, 'ecolor': 'black'})
    plt.yticks(size=15)
    plt.xticks(size=15)
    for i in range(3):
        [plt.scatter(x_labels[i], val, color='black') for val in std_values[i]]

    plt.subplot(2, 2, 2)
    plt.title(f'Opposite sign (Holm): \nW-F: {format_p(opp_p[("water", "food")])}, '
              f'W-mix: {format_p(opp_p[("water", "mix")])}, F-mix: {format_p(opp_p[("food", "mix")])}', size=25)
    plt.bar(x_labels, barplot_opposite, color=colors,
            yerr=barplot_opposite_err, capsize=10, error_kw={'elinewidth': 2, 'ecolor': 'black'})
    plt.yticks(size=15)
    plt.xticks(size=15)
    for i in range(3):
        [plt.scatter(x_labels[i], val, color='black') for val in opposite_values[i]]

    plt.subplot(2, 1, 2)
    for i in range(3):
        plt.plot(np.arange(len(mean_hist[i])), mean_hist[i], color=colors[i], label=x_labels[i])
        plt.fill_between(
            np.arange(
                len(mean_hist[i])), mean_hist[i] - std_hist[i], mean_hist[i] + std_hist[i], color=colors[i], alpha=0.2)
    plt.xticks(np.linspace(0, N_BINS - 1, N_BINS - 1), np.linspace(-1, 1, N_BINS - 1), fontsize=15)
    plt.legend()

    plt.savefig(join(PATH, 'mice_summary.jpg'))
    plt.savefig(join(PATH, 'mice_summary.svg'))
    plt.close()


def main():
    """Run every mouse on each week it has, and summarise the three weeks."""
    all_water = []
    all_food = []
    all_mix = []
    for mouse_dict in MICE:
        if WEEK_MIX in mouse_dict:
            mouse = Mouse(mouse_dict, mouse_dict[DAYS_MIX], mouse_dict[WEEK_MIX])
            processor = ModulationIndexBetween(mouse, 'water-food')
            all_mix.append(processor.run())
        if WEEK_TYPE_WATER in mouse_dict:
            mouse = Mouse(mouse_dict, mouse_dict[DAYS_WATER], mouse_dict[WEEK_TYPE_WATER])
            processor = ModulationIndexBetween(mouse, 'water')
            all_water.append(processor.run())
        if WEEK_TYPE_FOOD in mouse_dict:
            mouse = Mouse(mouse_dict, mouse_dict[DAYS_FOOD], mouse_dict[WEEK_TYPE_FOOD])
            processor = ModulationIndexBetween(mouse, 'food')
            all_food.append(processor.run())

    summary_mice(all_water, all_food, all_mix)


if __name__ == '__main__':
    main()
