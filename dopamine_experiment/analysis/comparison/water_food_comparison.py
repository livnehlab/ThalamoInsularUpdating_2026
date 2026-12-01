from os.path import join
import numpy as np
import pandas as pd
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

SAVE_PATH = join(FIGURES_PATH, 'comparison_water_food')


class CompareWaterFood(Processor):

    def __init__(self, mouse, *args, **kwargs):
        Processor.__init__(self, *args, **kwargs)
        self.mouse = mouse
        self.days = mouse.days
        self.n_trials = 40
        self.window = 5
        self.analyzer = MainAnalyzer()

    def analyze_day(self, day, trial_type):
        """Peak (or trough) baseline-subtracted cue response for one trial
        type on one day, averaged over a small window around the peak."""
        data = day.load_data_dict()
        activity = data['data_trials']
        normalized_activity = self.analyzer.min_max_trace(activity)
        index = np.where(np.array(data['classification']) == trial_type)[0][:self.n_trials]
        all_activity = pd.DataFrame([normalized_activity[i][:self.sec_hz * 4] for i in index])
        bl_sub = all_activity.sub(all_activity.iloc[:, :self.sec_hz * self.sec_pre_trial].mean(axis=1), axis=0)
        mean_response = bl_sub.mean(axis=0)

        # Decide if to take positive or negative peak
        is_positive = mean_response[int(self.sec_hz * 2.5):].mean() > 0
        if is_positive:
            max_response_idx = np.argmax(mean_response)
        else:
            max_response_idx = np.argmin(mean_response)
        max_response = mean_response[max_response_idx - self.window: max_response_idx + self.window].mean()
        return max_response

    def analyze(self):
        drank_response = self.analyze_day(self.days[0], self.drank)
        ate_response = self.analyze_day(self.days[-1], self.ate)
        neutral_water = self.analyze_day(self.days[0], self.neutral)
        neutral_food = self.analyze_day(self.days[-1], self.neutral)
        print(f'finished analyzing {self.mouse.name}')

        return drank_response, ate_response, neutral_water, neutral_food


def repeated_paired_ttest(all_mice):
    """
    Paired comparisons across the 3 comparisons of interest (drank-ate,
    drank-neutral_d, ate-neutral_a), corrected for multiple comparisons
    with the Holm-Bonferroni method.
    """
    all_mice = np.array(all_mice)
    drank = all_mice[:, 0]
    ate = all_mice[:, 1]
    neutral_d = all_mice[:, 2]
    neutral_a = all_mice[:, 3]

    comparisons = {
        'drank-ate': ttest_rel(drank, ate),
        'drank-neutral': ttest_rel(drank, neutral_d),
        'ate-neutral': ttest_rel(ate, neutral_a),
    }

    labels = list(comparisons.keys())
    # One tailed
    raw_p = [comparisons[l].pvalue / 2 for l in labels]
    reject, corrected_p, _, _ = multipletests(raw_p, alpha=0.05, method='holm')

    for label, p_raw, p_adj, rej in zip(labels, raw_p, corrected_p, reject):
        print(f'{label}: raw p={p_raw:.4f}, holm-adjusted p={p_adj:.4f}, significant={rej}')

    return [round(p, 4) for p in corrected_p]


def summary_visualize(all_mice):
    """Bar plot of drank/ate/neutral-water/neutral-food response across mice."""
    mice_data = all_mice
    title = 'mice water-food comparison'
    save_name = 'mice_water_food_cue'

    water_vals = [m[0] for m in mice_data]
    food_vals = [m[1] for m in mice_data]
    neutral_w_vals = [m[2] for m in mice_data]
    neutral_f_vals = [m[3] for m in mice_data]

    water = np.mean(water_vals)
    food = np.mean(food_vals)
    neutral_w = np.mean(neutral_w_vals)
    neutral_f = np.mean(neutral_f_vals)

    sem = [np.std(v) / np.sqrt(len(v)) for v in [water_vals, food_vals, neutral_w_vals, neutral_f_vals]]

    ttest_results = repeated_paired_ttest(mice_data)
    adjusted_title = title + \
        f'\ndrank-ate: {ttest_results[0]}, drank-neutral: {ttest_results[1]}, ate-neutral: {ttest_results[2]}'

    labels = ['drank', 'ate', 'neutral \nwater day', 'neutral \nfood day']
    plt.figure(figsize=[10, 6])
    plt.title(adjusted_title)
    plt.bar(labels, [water, food, neutral_w, neutral_f], color=['darkblue', 'darkred', 'lightblue', 'lightcoral'],
            yerr=sem, capsize=8, error_kw={'elinewidth': 2, 'ecolor': 'black', 'capthick': 2})
    for mouse in mice_data:
        plt.plot(labels, mouse, c='lightgrey')

    plt.savefig(join(SAVE_PATH, f'{save_name}.jpg'))
    plt.savefig(join(SAVE_PATH, f'{save_name}.svg'))
    plt.close()


def main():
    all_responses = []
    for m in ALL_MICE:
        mouse = Mouse(m)
        process = CompareWaterFood(mouse)
        all_responses.append(process.analyze())
    summary_visualize(all_responses)


if __name__ == '__main__':
    main()