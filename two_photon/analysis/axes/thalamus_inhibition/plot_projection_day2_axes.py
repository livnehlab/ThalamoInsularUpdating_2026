"""Plot the ongoing activity of each day of the optogenetic inhibition weeks on the day-2 axis.

For the water and the food week in turn, takes the projection of days 1-3 (the
a session on food days) on the day-2 axis from the projection dictionary built
by create_dict_dot_product.py, smooths it, scales it to its start, and plots
the three days one above the other with the light onset and offset marked.
Saves one figure per mouse and reward under
RESULTS_PATH/axes/opto_thalamus/day2_axis_plots.
"""
import numpy as np
import matplotlib.pyplot as plt
from os.path import join
from scipy.ndimage import uniform_filter1d

from core.config import *
from core.mouse import Mouse
from core.experiment_constants import ExperimentConstants
from analysis.axes.axes_analyzer import AxesAnalyzer

MICE = OPTO_MICE

PATH = join(RESULTS_PATH, 'axes', 'opto_thalamus', 'day2_axis_plots')
SMOOTH_SEC = 24
BASELINE_ITIS = 10  # each day is scaled by its mean over the first 10 ITIs, so the start sits at 1

plt.rcParams['svg.fonttype'] = 'none'


class Day2Axis(ExperimentConstants):
    """Plots the projection of each day of one mouse on its day-2 axis."""

    def __init__(self, mouse, reward, *args, **kwargs):
        ExperimentConstants.__init__(self, *args, **kwargs)
        self.mouse = mouse
        self.days = [day for day in mouse.days if day.name[-1] != 'b']
        self.reward = reward
        self.flat_parameter = int(SMOOTH_SEC * mouse.sec_hz)
        self.analyzer = AxesAnalyzer(mouse.sec_hz)
        self.iti_size = self.analyzer.iti_slice
        self.dict_path = join(mouse.week.data_dir_path, 'axes', f'{mouse.name}_dot_products_dict.npy')

    def visualize(self, dot_products, light_onsets):
        """Plot the three days one above the other, with the light onset and offset as dashed lines."""
        if self.reward == 'water':
            color = 'darkblue'
        else:
            color = 'darkred'

        plt.figure(figsize=[18, 18])
        plt.suptitle(f'{self.mouse.name} ongoing activity on day2 axis', fontsize=30)

        for i in range(3):
            plt.subplot(3, 1, i + 1)
            plt.title(f'{self.reward} day {i + 1}')
            plt.scatter(np.arange(len(dot_products[i])), dot_products[i], edgecolors='None', color=color)
            plt.axvline(x=light_onsets[i][0], color='black', linestyle='--')
            plt.axvline(x=light_onsets[i][1], color='black', linestyle='--')
            plt.ylabel('Position on axis', fontsize=20)
            plt.ylim(min(min(dot_products[i] - 0.1), 0), max(max(dot_products[i] + 0.1), 1))
            plt.xticks(fontsize=15)
            plt.yticks(fontsize=15)

        plt.savefig(join(PATH, f'{self.mouse.name}_{self.reward}_day2_axis.jpg'))
        plt.close()

    def run(self):
        """Project every day on the day-2 axis, scale it to its start, and plot."""
        products_dict = np.load(self.dict_path, allow_pickle=True)[()]

        dot_products = []
        light_onsets = []
        for day in self.days:
            length_day = self.analyzer.day_length(products_dict[day.name])
            day_on_axis2 = uniform_filter1d(products_dict[day.name]['vector_2'][:length_day], self.flat_parameter)
            dot_products.append(day_on_axis2 / np.mean(day_on_axis2[:BASELINE_ITIS * self.iti_size]))
            light_onsets.append(self.analyzer.find_opto_onsets(day, products_dict[day.name]['relevant_trials']))

        self.visualize(dot_products, light_onsets)


def main():
    """Plot every mouse of both optogenetic inhibition weeks, water and food."""
    for reward in ['water', 'food']:
        days = f'opto_{reward}_days'
        week = f'opto_{reward}_week'
        for mouse_p in MICE:
            if week in mouse_p.keys():
                mouse = Mouse(mouse_p, mouse_p[days], mouse_p[week])
                Day2Axis(mouse, reward).run()
                print(f'finished processing {mouse.name}')


if __name__ == '__main__':
    main()
