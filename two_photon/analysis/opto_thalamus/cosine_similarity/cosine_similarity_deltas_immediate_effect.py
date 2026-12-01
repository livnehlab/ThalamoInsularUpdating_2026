"""Cosine similarity delta at the start of the light, the control days against the opto day.

The delta of a day is the population vector of the trials before the light starts against
the ones right after it.
"""
import numpy as np
import matplotlib.pyplot as plt
from os.path import join
from scipy.stats import ttest_rel

from core.config import *
from core.mouse import Mouse
from core.experiment_constants import ExperimentConstants
from analysis.opto_thalamus.opto_analyzer import OptoAnalyzer, N_TRIALS_BEFORE, MIN_NORMALIZER

plt.rcParams['svg.fonttype'] = 'none'

MICE = OPTO_MICE
REWARDS = ('water', 'food')

PATH = join(RESULTS_PATH, 'opto_thalamus', 'cosine_similarity')
NORMALIZED_LABELS = ['Control1', 'Opto']
NORMALIZED_COLORS = ['dimgray', 'firebrick']

SMOOTHING_WINDOW = 2  # trials the population vector is smoothed over
N_BL = 20  # trials taken as the baseline of the population vector


class CosineSimilarityImmediateEffect(ExperimentConstants):
    """Cosine similarity delta of one mouse at the start of the light, one value per day."""

    def __init__(self, mouse, reward, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.mouse = mouse
        self.days = self.mouse.days
        self.sec_hz = mouse.sec_hz
        self.week_data = mouse.week.data_dir_path
        self.reward = reward
        if self.reward == 'water':
            self.dict_onsets = join(self.week_data, 'water_licks_onsets.npy')
            self.response = 'drank_index'
        else:
            self.dict_onsets = join(self.week_data, 'food_consumption_onsets.npy')
            self.response = 'ate_index'
        self.opto_analyzer = OptoAnalyzer(self.sec_hz)

    def calculate_cosine_similarity_delta(self, day, day_data, onsets):
        """The population vector of one day before the light starts against the one right after it."""
        # The same number of trials before the light starts and right after it
        n_trials = N_TRIALS_BEFORE[self.reward]
        pv_values, light_trials = self.opto_analyzer.calculate_population_vector(
            day, day_data, onsets, SMOOTHING_WINDOW, N_BL, False)
        mean_start = np.mean(pv_values[light_trials[0] - n_trials: light_trials[0]])
        mean_stop = np.mean(pv_values[light_trials[0]: light_trials[0] + n_trials])
        return mean_start - mean_stop

    def run(self):
        """The delta of every day of the week, leaving out second sessions of the same date."""
        days = [day for day in self.days if day.name[-1] != 'b']
        responses = np.load(join(self.week_data, 'dict_mean_responses_per_trial.npy'), allow_pickle=True)[()]
        onsets = np.load(self.dict_onsets, allow_pickle=True)[()]
        deltas = [self.calculate_cosine_similarity_delta(
            days[i], responses[f'day{i + 1}_reward'], onsets[days[i].name][self.response])
            for i in range(len(days))]

        print(f'finished data processing {self.mouse.name}')
        return deltas


def mean_mice_pv(all_deltas, main_title, save_name):
    """The mean normalized delta of every day over the mice, with the mice drawn over it.

    Divides the delta of the first control day and of the opto day by the delta
    of the second control day, and compares the two (one-tailed paired t-test).
    """
    save_name = f'{save_name}_normalized'
    all_deltas = [np.array([mouse[0], mouse[2]]) / max(abs(mouse[1]), MIN_NORMALIZER)
                  for mouse in all_deltas]
    ttest = round(ttest_rel([mouse[0] for mouse in all_deltas], [mouse[1] for mouse in all_deltas])[1] / 2, 3)
    title = f'{main_title} normalized: {ttest}'
    x_labels = NORMALIZED_LABELS
    colors = NORMALIZED_COLORS

    plt.figure(figsize=[12, 9])
    plt.suptitle(title, fontsize=24)
    all_values = np.hstack(all_deltas)
    values_by_day = [np.mean([mouse[day] for mouse in all_deltas]) for day in range(len(x_labels))]
    sem_by_day = [np.std([mouse[day] for mouse in all_deltas]) / np.sqrt(len(all_deltas))
                  for day in range(len(x_labels))]

    plt.bar(x_labels, values_by_day, color=colors, yerr=sem_by_day, capsize=10,
            error_kw={'elinewidth': 3, 'ecolor': 'black', 'capthick': 3})
    for mouse in all_deltas:
        plt.plot(x_labels, mouse, color='gray')
    plt.ylabel('Delta', fontsize=16)
    plt.ylim(min(-0.2, min(all_values) - 0.2), max(1.2, max(all_values) + 0.2))

    plt.savefig(join(PATH, f'{save_name}.jpg'))
    plt.close()


def main():
    """Deltas at the start of the light of every opto mouse, for both rewards."""
    for reward in REWARDS:
        week_type = f'opto_{reward}_week'
        days = f'opto_{reward}_days'
        all_deltas = []
        for mouse_dict in MICE:
            if week_type in mouse_dict.keys():
                mouse = Mouse(mouse_dict, mouse_dict[days], mouse_dict[week_type])
                all_deltas.append(CosineSimilarityImmediateEffect(mouse, reward).run())

        title = f'{reward} cosine similarity deltas start'
        save_name = f'{reward}_all_mice_deltas_start'
        mean_mice_pv(all_deltas, title, save_name)


if __name__ == '__main__':
    main()