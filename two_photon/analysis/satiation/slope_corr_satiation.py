"""Stability of the reward responses within a day and across days, without behavioural matching.

Part of the satiation analyses. For every mouse of the water and of the food
consumption experiments with optogenetic inhibition, correlates the responses of
all cells at the start of day 1 with the end of day 1 (the start of day 1b for
food), and with the start of day 2. The summary figure compares the two across
mice, with one-sided paired t-tests, for water and food side by side.
"""
import numpy as np
from os.path import join
import matplotlib.pyplot as plt
from scipy.stats import ttest_rel

from core.config import *
from core.mouse import Mouse
from core.experiment_constants import ExperimentConstants
from analysis.satiation.behavior_normalized.satiation_analyzer import N_TRIALS

plt.rcParams['svg.fonttype'] = 'none'

MICE = ALL_MICE

PATH = join(RESULTS_PATH, 'satiation', 'slope_corr')


class SlopeCorr(ExperimentConstants):
    """Correlation and slope of the reward responses of one mouse, within day 1 and between days 1 and 2."""

    def __init__(self, mouse, reward, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.mouse = mouse
        self.reward = reward
        self.week = self.mouse.week
        self.n_trials = N_TRIALS

    def run(self):
        """Correlations and slopes of day 1 start against day 1 end, and against day 2 start."""
        dict_responses = np.load(
            join(self.week.data_dir_path, 'dict_mean_responses_per_trial.npy'), allow_pickle=True)[()]

        responses_day1 = dict_responses['day1_reward']
        responses_day2 = dict_responses['day2_reward']

        start_day1 = [np.mean(responses_day1[cell][:self.n_trials]) for cell in range(len(responses_day1))]
        start_day2 = [np.mean(responses_day2[cell][:self.n_trials]) for cell in range(len(responses_day2))]

        if self.reward == 'water':
            end_day1 = [np.mean(responses_day1[cell][-self.n_trials:]) for cell in range(len(responses_day1))]
        else:
            day1b = dict_responses['day1b_reward']
            end_day1 = [np.mean(day1b[cell][:self.n_trials]) for cell in range(len(day1b))]

        slope_1 = np.polyfit(start_day1, end_day1, 1)[0]
        corr_1 = np.corrcoef(start_day1, end_day1)[0, 1]
        slope_start = np.polyfit(start_day1, start_day2, 1)[0]
        corr_start = np.corrcoef(start_day1, start_day2)[0, 1]

        print(f'finished {self.mouse.name}')
        return [corr_1, corr_start], [slope_1, slope_start]


def add_pvalue_bracket(ax, x1, x2, y, p):
    """Draw a bracket between x1 and x2 at height y with p-value label."""
    ax.plot([x1, x1, x2, x2], [y, y + 0.01, y + 0.01, y], color='black', lw=1.2)
    ax.text((x1 + x2) / 2, y + 0.015, f'p={p:.4f}', ha='center', va='bottom', fontsize=11)


def summary_combined(all_corr, all_slope):
    """Summary figure across mice: correlations and slopes, water and food side by side."""
    reward_styles = {
        'water': ('steelblue', 'lightblue'),
        'food': ('darkorange', 'moccasin'),
    }

    fig, axes = plt.subplots(1, 2, figsize=(35, 18))
    fig.suptitle('Summary satiation slope, corr - water & food', size=30)

    for col, (analysis_name, all_data) in enumerate(
            [('Correlation', all_corr), ('Slope', all_slope)]):
        ax = axes[col]
        ax.set_title(analysis_name, fontsize=25)

        positions = [0, 1, 2.5, 3.5]
        tick_labels = ['Same day', 'Start 2 days', 'Same day', 'Start 2 days']
        all_means, all_sems, all_colors = [], [], []
        grouped = {}  # reward -> (same_day_vals, start_2_vals)

        for r_idx, reward in enumerate(['water', 'food']):
            responses = all_data[reward]
            same_day = [m[0] for m in responses]
            start_2 = [m[1] for m in responses]
            grouped[reward] = (same_day, start_2)

            all_means += [np.mean(same_day), np.mean(start_2)]
            all_sems += [np.std(same_day) / np.sqrt(len(same_day)),
                         np.std(start_2) / np.sqrt(len(start_2))]
            all_colors += list(reward_styles[reward])

            # Per-mouse lines within group
            offset = r_idx * 2.5
            for mouse in responses:
                ax.plot([offset, offset + 1], mouse, color='gray')

        ax.bar(positions, all_means, yerr=all_sems, color=all_colors,
               width=0.8, capsize=6, error_kw=dict(elinewidth=1.5))
        if analysis_name == 'Correlation':
            ax.set_yticks([0, 0.5, 1])
        else:
            ax.set_yticks([0, 0.5, 1, 1.5])

        # P-values
        y_max = max(m + s for m, s in zip(all_means, all_sems))
        bracket_gap = (ax.get_ylim()[1] - ax.get_ylim()[0]) * 0.05

        # Within water: same_day vs start_2
        w_same, w_start = grouped['water']
        p_water = round(ttest_rel(w_same, w_start)[1] / 2, 4)
        add_pvalue_bracket(ax, 0, 1, y_max + bracket_gap, p_water)

        # Within food: same_day vs start_2
        f_same, f_start = grouped['food']
        p_food = round(ttest_rel(f_same, f_start)[1] / 2, 4)
        add_pvalue_bracket(ax, 2.5, 3.5, y_max + bracket_gap, p_food)

        ax.set_xticks(positions)
        ax.set_xticklabels(tick_labels, fontsize=13)
        ax.tick_params(axis='y', labelsize=15)

        # Group labels
        ax2 = ax.twiny()
        ax2.set_xlim(ax.get_xlim())
        ax2.set_xticks([0.5, 3.0])
        ax2.set_xticklabels(['Water', 'Food'], fontsize=18)
        ax2.tick_params(top=False, bottom=True, labeltop=False, labelbottom=True, pad=35)

    plt.tight_layout()
    plt.savefig(join(PATH, 'combined_water_food_summary_satiation.jpg'))
    plt.savefig(join(PATH, 'combined_water_food_summary_satiation.svg'))
    plt.close()


def main():
    """Analyse every water and food mouse, then plot the combined summary."""
    all_corr = {'water': [], 'food': []}
    all_slope = {'water': [], 'food': []}

    for reward in ['water', 'food']:
        days = f'opto_{reward}_days'
        week = f'opto_{reward}_week'
        for mouse_dict in MICE:
            if week in mouse_dict.keys():
                mouse = Mouse(mouse_dict, mouse_dict[days], mouse_dict[week])
                processor = SlopeCorr(mouse, reward)
                corr, slope = processor.run()
                all_corr[reward].append(corr)
                all_slope[reward].append(slope)

    summary_combined(all_corr, all_slope)


if __name__ == '__main__':
    main()
