"""Percentage of trials the mouse consumed the reward in, control days against the opto day.

One figure for every group of mice and reward, with the paired comparisons between the days.
"""
import numpy as np
import matplotlib.pyplot as plt
from os.path import join
from itertools import combinations
from scipy.stats import ttest_rel
from statsmodels.stats.multitest import multipletests

from core.config import *
from core.mouse import Mouse
from core.main_analyzer import MainAnalyzer
from core.experiment_constants import ExperimentConstants

plt.rcParams['svg.fonttype'] = 'none'

MICE_GROUPS = {'opto': OPTO_MICE, 'control': OPTO_CONTROL_MICE}
REWARDS = ('water', 'food')

# Runs taken from each day: the phase after the light is off, where the natural signs of
# satiation that the light might block start to appear
N_RUNS = 4

DAY_LABELS = ['Control1', 'Control2', 'Opto']
PATH = join(RESULTS_PATH, 'opto_thalamus', 'opto_behavior')


class ConsumptionCalculation(ExperimentConstants):
    """Consumption percentage of one mouse, day by day."""

    def __init__(self, mouse, reward, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.mouse = mouse
        self.reward = reward
        self.days = self.mouse.days
        self.sec_hz = mouse.sec_hz
        self.main_analyzer = MainAnalyzer(self.sec_hz)

    def find_consumption_perc(self, day):
        """Percentage of the reward trials of one day the mouse consumed the reward in."""
        dicts_data, _ = day.load_inputs_dict_per_run()
        trials_type = self.main_analyzer.change_to_regular_opto_trials(
            day, np.hstack([d['trials_classification'] for d in dicts_data[:N_RUNS]]))
        cues = self.main_analyzer.change_to_regular_opto_cues(
            day, np.hstack([d['cues'] for d in dicts_data[:N_RUNS]]))

        if self.reward == 'water':
            no_consumption_trials = len(np.where(trials_type == day.not_drank)[0])
            all_trials = len(np.where(cues == day.fluid_signal)[0])
        else:
            no_consumption_trials = len(np.where((trials_type == day.not_ate) |
                                                 (trials_type == day.not_ate_licked))[0])
            all_trials = len(np.where(cues == day.pellet_signal)[0])

        return (all_trials - no_consumption_trials) / all_trials * 100

    def run(self):
        """Consumption percentage of every day, leaving out second sessions of the same date."""
        relevant_days = [day for day in self.days if day.name[-1] != 'b']
        return [self.find_consumption_perc(day) for day in relevant_days]


def run_stats(group):
    """Holm corrected paired t-test between every two days of one group of mice."""
    pairs = list(combinations(range(len(group[0])), 2))
    p_values = [ttest_rel([mouse[day1] for mouse in group], [mouse[day2] for mouse in group])[1] / 2
                for day1, day2 in pairs]
    _, corrected_p, _, _ = multipletests(p_values, method='holm')
    return dict(zip(pairs, corrected_p))


def format_p(p):
    """The p value as it is written into a title."""
    if p < 0.001:
        return 'p<0.001'
    return f'p={p:.3f}'


def visualize_mice_consumption(rewards_summary):
    """One subplot per group of mice and reward: the mean of every day, with the mice over it."""
    plt.figure(figsize=[21, 12])
    plt.suptitle('Rewards consumption- summary', size=20)

    for i, (group_title, group) in enumerate(rewards_summary):
        plt.subplot(len(rewards_summary), 1, i + 1)
        days = range(len(group[0]))
        mice_mean = [np.mean([mouse[day] for mouse in group]) for day in days]
        mice_sem = [np.std([mouse[day] for mouse in group]) / np.sqrt(len(group)) for day in days]

        corrected_p = run_stats(group)
        posthoc_str = '   '.join(f'{DAY_LABELS[day1]} vs {DAY_LABELS[day2]}: {format_p(p)}'
                                 for (day1, day2), p in corrected_p.items())
        plt.title(f'{group_title}  |  {posthoc_str}', size=10)

        plt.bar(DAY_LABELS, mice_mean, yerr=mice_sem, capsize=6,
                error_kw={'elinewidth': 1.5, 'ecolor': 'black'})
        for mouse in group:
            plt.plot(DAY_LABELS, mouse, c='gray')

    plt.tight_layout()
    plt.savefig(join(PATH, 'summary_rewards_consumption.jpg'))
    plt.savefig(join(PATH, 'summary_rewards_consumption.svg'))
    plt.close()


def main():
    """Collect the consumption of every group of mice and reward, and plot them together."""
    rewards_summary = []
    for group_name, mice in MICE_GROUPS.items():
        for reward in REWARDS:
            week = f'opto_{reward}_week'
            days = f'opto_{reward}_days'
            mice_consumption = []
            for mouse_dict in mice:
                if week in mouse_dict.keys():
                    mouse = Mouse(mouse_dict, mouse_dict[days], mouse_dict[week])
                    calculation = ConsumptionCalculation(mouse, reward)
                    mice_consumption.append(calculation.run())
                    print(f'finished {mouse.name}')
            if len(mice_consumption):
                rewards_summary.append((f'{reward.capitalize()} {group_name}', mice_consumption))
    visualize_mice_consumption(rewards_summary)


if __name__ == '__main__':
    main()
