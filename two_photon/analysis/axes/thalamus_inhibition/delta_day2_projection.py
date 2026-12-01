"""Measure how far the day-2 axis projection moves while the light is on.

For each mouse of the optogenetic inhibition weeks (water and food), takes the
projection of days 1-3 (the a session on food days) on the day-2 axis, scaled
to its start. The delta of each day is the mean over the first ITIs under the
light minus the mean over the last ITIs under the light. Plots summaries across
mice of the first control day against the opto day, with a one-tailed paired
t-test. Saves under
RESULTS_PATH/axes/opto_thalamus/day2_axis_delta.
"""
import numpy as np
import matplotlib.pyplot as plt
from os.path import join
from scipy.stats import ttest_rel

from core.config import *
from core.mouse import Mouse
from core.experiment_constants import ExperimentConstants
from analysis.axes.axes_analyzer import AxesAnalyzer

MICE = OPTO_MICE

PATH = join(RESULTS_PATH, 'axes', 'opto_thalamus', 'day2_axis_delta')
N_TRIALS = 9  # ITIs averaged at the start and at the end of the light
BASELINE_ITIS = 10  # each day is scaled by its mean over the first 10 ITIs, so the start sits at 1

plt.rcParams['svg.fonttype'] = 'none'


class Day2DuringDelta(ExperimentConstants):
    """Computes the delta under the light on the day-2 axis for one mouse."""

    def __init__(self, mouse, reward, n_trials, *args, **kwargs):
        ExperimentConstants.__init__(self, *args, **kwargs)
        self.mouse = mouse
        self.days = [day for day in mouse.days if day.name[-1] != 'b']
        self.reward = reward
        self.n_trials = n_trials
        self.analyzer = AxesAnalyzer(mouse.sec_hz)
        self.iti_size = self.analyzer.iti_slice
        self.dict_path = join(mouse.week.data_dir_path, 'axes', f'{mouse.name}_dot_products_dict.npy')

    def find_delta(self, day_name, dot_product, light_onsets):
        """Mean over the first ITIs under the light, minus the mean over the last ITIs under the light.

        An empty window gives NaN.
        """
        window = self.n_trials * self.iti_size
        light_start, light_end = light_onsets
        start_light = dot_product[light_start:light_start + window]
        end_light = dot_product[max(light_end - window, 0):light_end]

        if len(start_light) == 0 or len(end_light) == 0:
            print(f'{self.mouse.name} {day_name}: empty light window '
                  f'(light {light_start}-{light_end}, day length {len(dot_product)})')
            return np.nan
        return np.mean(start_light) - np.mean(end_light)

    def run(self):
        """Compute the delta of every day and return them in day order."""
        products_dict = np.load(self.dict_path, allow_pickle=True)[()]

        deltas = []
        for day in self.days:
            light_onsets = self.analyzer.find_opto_onsets(day, products_dict[day.name]['relevant_trials'])
            day_values = products_dict[day.name]['vector_2']
            dot_product = day_values / np.mean(day_values[:BASELINE_ITIS * self.iti_size])
            deltas.append(self.find_delta(day.name, dot_product, light_onsets))

        return deltas


def plot_delta(values, labels, reward, title, file_name):
    """Mean across mice with SEM, each mouse as a gray line, and a one-tailed paired t-test.

    values is mice x (control, opto). Mice with a NaN are left out.
    """
    colors = ['darkblue', 'darkgreen'] if reward == 'water' else ['darkred', 'darkgreen']
    values = values[~np.isnan(values).any(axis=1)]
    p_value = round(ttest_rel(values[:, 0], values[:, 1])[1] / 2, 3)
    mean_values = values.mean(axis=0)
    sem_values = values.std(axis=0) / np.sqrt(len(values))

    plt.figure(figsize=[12, 12])
    plt.suptitle(f'{title}\nn={len(values)}, p_value: {p_value}', fontsize=30)
    plt.bar(labels, mean_values, color=colors, yerr=sem_values, capsize=10,
            error_kw={'elinewidth': 2, 'ecolor': 'black'})
    for mouse in values:
        plt.plot(labels, mouse, color='gray', alpha=0.5)
    plt.ylabel('Position on axis delta', fontsize=20)
    plt.xticks(fontsize=15)
    plt.yticks(fontsize=15)

    plt.savefig(join(PATH, f'{file_name}.jpg'))
    plt.savefig(join(PATH, f'{file_name}.svg'))
    plt.close()


def summary_mice(mice_delta, reward):
    """Plot the first control day against the opto day across mice."""
    mice_delta = np.array(mice_delta)  # mice x days
    plot_delta(mice_delta[:, [0, 2]], ['control1', 'opto'], reward,
               f'Day2 axis {reward} during delta summary',
               f'summary_{reward}_during_delta_day2_axis')


def main():
    """Compute the deltas of every mouse, then the summaries, for the water and the food week."""
    for reward in ['water', 'food']:
        days = f'opto_{reward}_days'
        week = f'opto_{reward}_week'
        mice_deltas = []
        for mouse_p in MICE:
            if week in mouse_p.keys():
                # YP83 is left out of the water week: the end of its opto day is problematic.
                if reward == 'water' and mouse_p == MOUSE_YP83:
                    continue
                mouse = Mouse(mouse_p, mouse_p[days], mouse_p[week])
                mice_deltas.append(Day2DuringDelta(mouse, reward, n_trials=N_TRIALS).run())
                print(f'finished processing {mouse.name}')
        summary_mice(mice_deltas, reward)


if __name__ == '__main__':
    main()