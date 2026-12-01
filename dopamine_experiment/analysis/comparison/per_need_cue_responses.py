import numpy as np
import pandas as pd
from os.path import join
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import ttest_rel
from statsmodels.stats.multitest import multipletests
plt.rcParams['svg.fonttype'] = 'none'

from core.configurations import *
from core.mouse import Mouse
from core.processor import Processor
from core.main_analyzer import MainAnalyzer

SAVE_PATH = join(FIGURES_PATH, 'cue_responses_needs')


class CompareWaterFood(Processor):

    def __init__(self, mouse, *args, **kwargs):
        Processor.__init__(self, *args, **kwargs)
        self.mouse = mouse
        self.days = mouse.days
        self.n_trials = 40
        self.window = self.days[0].sec_hz // 4
        self.analyzer = MainAnalyzer()

    def visualize(self, days_responses, days_errors):
        """Bar plot of this mouse's drank/ate/neutral cue response."""
        trials_types = ['drank', 'ate', 'neutral']
        colors = ['darkblue', 'darkred', 'darkgreen']
        titles = ['day2-thirsty', 'day3-hungry']

        fig = plt.figure(figsize=(27, 21))
        plt.suptitle(f'Water-food traces {self.mouse.name}', fontsize=30)

        for i in range(2):
            plt.subplot(2, 1, i + 1)
            plt.title(titles[i], fontsize=25)
            plt.bar(trials_types, days_responses[i], yerr=days_errors[i], color=colors,
                    capsize=10, error_kw={'elinewidth': 2, 'capthick': 2})
            plt.yticks(fontsize=20)
            plt.xticks(fontsize=20)

        plt.savefig(join(SAVE_PATH, f'{self.mouse.name}.jpg'))
        plt.close()

    def analyze_day(self, day):
        """This day's mean cue response for drank/ate/neutral trials:
        baseline-subtracted, windowed around each trial type's own peak during the cue."""
        data = day.load_data_dict()
        activity_trials = data['data_trials']
        normalized_activity = self.analyzer.min_max_trace(activity_trials)
        trial_types = np.array(data['classification'])

        all_responses = []
        all_errors = []
        for trial_type in [day.drank, day.ate, day.neutral]:
            max_response = []
            sem_response = 0
            index = np.where(trial_types == trial_type)[0][:self.n_trials]
            if len(index):
                activity = pd.DataFrame([normalized_activity[i] for i in index])
                bl_sub = activity.sub(activity.iloc[:, :self.sec_hz * self.sec_pre_trial].mean(axis=1), axis=0)
                mean_response = bl_sub.mean(axis=0)[:self.sec_hz * 4]

                is_positive = mean_response[int(self.sec_hz * 2.5):].mean() > 0
                if is_positive:
                    max_response_idx = np.argmax(mean_response)
                else:
                    max_response_idx = np.argmin(mean_response)

                window_slice = slice(max_response_idx - self.window, max_response_idx + self.window)

                # per-trial value at the same window, used to compute SEM across trials
                per_trial_response = bl_sub.iloc[:, :self.sec_hz * 4].iloc[:, window_slice].mean(axis=1)

                max_response = mean_response[window_slice].mean()
                sem_response = per_trial_response.std(ddof=0) / np.sqrt(len(per_trial_response)) \
                    if len(per_trial_response) > 1 else 0

            all_responses.append(max_response)
            all_errors.append(sem_response)
        return all_responses, all_errors

    def analyze(self):
        """Analyzing mouse when thirsty (days[1]) and hungry (days[2])"""
        days_results = [self.analyze_day(day) for day in [self.days[1], self.days[2]]]
        days_responses = [r[0] for r in days_results]
        days_errors = [r[1] for r in days_results]
        self.visualize(days_responses, days_errors)
        print(f'finished analyzing {self.mouse.name}')
        return days_responses


def calculate_pvalues(mice):
    """Paired t-tests (Food-Neutral, Food-Water, Neutral-Water), Holm-Bonferroni corrected."""
    water = np.array(mice[0])
    food = np.array(mice[1])
    neutral = np.array(mice[2])

    comparisons = {
        'Food-Neutral': ttest_rel(food, neutral),
        'Food-Water': ttest_rel(food, water),
        'Neutral-Water': ttest_rel(neutral, water),
    }

    labels = list(comparisons.keys())
    # One tailed
    raw_p = [comparisons[l].pvalue / 2 for l in labels]
    reject, corrected_p, _, _ = multipletests(raw_p, alpha=0.05, method='holm')


    for label, p_raw, p_adj, rej in zip(labels, raw_p, corrected_p, reject):
        print(f'{label}: raw p={p_raw:.4f}, holm-adjusted p={p_adj:.4f}, significant={rej}')

    ttest_pv = [round(p, 4) for p in corrected_p]
    return ttest_pv


def visualize_mice(all_mice):
    """Group summary: mean +/- SEM drank/ate/neutral cue response across all
    mice, one panel per day (thirsty, hungry), with pairwise t-test p-values """
    trials_types = ['drank', 'ate', 'neutral']
    colors = ['darkblue', 'darkred', 'darkgreen']
    titles = ['day2-thirsty', 'day3-hungry']

    fig = plt.figure(figsize=(27, 21))
    plt.suptitle(f'Cue responses', fontsize=30)
    for i in range(2):
        relevant_days = [[mouse[i][t] for mouse in all_mice] for t in range(3)]
        mean_days = [np.mean(day) for day in relevant_days]
        sem_days = [np.std(day) / np.sqrt(len(day)) if len(day) > 1 else 0
                    for day in relevant_days]
        ttest_pv = calculate_pvalues(relevant_days)
        f_n, f_w, w_n = ttest_pv
        plt.subplot(2, 1, i + 1)
        plt.title(f'{titles[i]}\nf-w: {f_w}, w-n: {w_n}, f-n: {f_n}', fontsize=25)
        plt.bar(trials_types, mean_days, yerr=sem_days, color=colors,
                capsize=10, error_kw={'elinewidth': 2, 'capthick': 2})
        for mouse in all_mice:
            plt.plot(mouse[i], color='gray', alpha=0.5)
        plt.yticks(fontsize=20)
        plt.xticks(fontsize=20)
    plt.savefig(join(SAVE_PATH, 'all_mice.jpg'))
    plt.savefig(join(SAVE_PATH, 'all_mice.svg'))
    plt.close()


def main():
    mice_responses = []
    for mouse_dict in ALL_MICE:
        mouse = Mouse(mouse_dict)
        mice_responses.append(CompareWaterFood(mouse).analyze())
    visualize_mice(mice_responses)


if __name__ == '__main__':
    main()
