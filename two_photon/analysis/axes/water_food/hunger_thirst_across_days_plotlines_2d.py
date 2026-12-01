"""Plot two days of one mouse as a trajectory in the plane of two axes.

Each point is one frame of the concatenated ITIs, placed by its projection on
the two axes and coloured by time within the day. One figure per mouse:

    hunger and thirst week  days 2 and 4 on the water and the food axes.
    optogenetic weeks       days 1 and 2 on the day-1 and the day-2 axes, for
                            the water week and the food week.

Each day is cut at the last trial used for its axis. A food day is made of both
sessions: session a up to that trial, followed by the start of session b used
for the axis, up to its last axis trial. The two are joined before smoothing.
"""
import numpy as np
import matplotlib.pyplot as plt
from os.path import join
from scipy.ndimage import uniform_filter1d

from core.config import *
from core.mouse import Mouse
from core.experiment_constants import ExperimentConstants
from analysis.axes.axes_analyzer import AxesAnalyzer

DICT_NAME = 'dot_products_dict.npy'
PATH = join(RESULTS_PATH, 'axes', 'water_food', 'axes_projections_across_days')

plt.rcParams['svg.fonttype'] = 'none'


class BetweenDaysAxis(ExperimentConstants):
    """Trajectory of two days of one mouse in the plane of two axes."""

    def __init__(self, mouse, dict_name, needs_week, is_water=True, *args, **kwargs):
        ExperimentConstants.__init__(self, *args, **kwargs)
        self.mouse = mouse
        self.days = mouse.days
        self.week = mouse.week
        self.needs_week = needs_week
        self.is_water = is_water
        self.flat_parameter = int(30 * mouse.sec_hz)
        self.analyzer = AxesAnalyzer(mouse.sec_hz)
        self.dict_path = join(self.week.data_dir_path, 'axes', f'{self.mouse.name}_{dict_name}')

    def find_b_session(self, day):
        """Return the session b that follows the session a of a food day, or None (water days have no b)."""
        names = [d.name for d in self.days]
        index = names.index(day.name)
        if index + 1 < len(self.days) and names[index + 1][-1] == 'b':
            return self.days[index + 1]
        return None

    def visualize(self, dot_products):
        """Scatter the two days in the plane of the two axes, coloured by time within the day."""
        day1_spaces = np.linspace(0, 1, len(dot_products[0]))
        day2_spaces = np.linspace(0, 1, len(dot_products[2]))
        if self.needs_week:
            suptitle = 'Ongoing activity water2-food4'
            plot_labels = ['day2-water', 'day4-food']
            colors = [plt.cm.Blues(day1_spaces), plt.cm.Reds(day2_spaces)]
            axes_labels = ['axis-thirst', 'axis-hunger']
            name = f'water_food_{self.mouse.name}'
        elif self.is_water:
            suptitle = 'Ongoing activity water'
            plot_labels = ['water1', 'water2']
            colors = [plt.cm.Blues(day1_spaces), plt.cm.Greens(day2_spaces)]
            axes_labels = ['axis-day1', 'axis-day2']
            name = f'water_days_{self.mouse.name}'
        else:
            suptitle = 'Ongoing activity food'
            plot_labels = ['food1', 'food2']
            colors = [plt.cm.Reds(day1_spaces), plt.cm.OrRd(day2_spaces)]
            axes_labels = ['axis-day1', 'axis-day2']
            name = f'food_days_{self.mouse.name}'

        plt.figure(figsize=[18, 18])
        plt.suptitle(f'{suptitle} {self.mouse.name}', fontsize=30)

        min_value = max(min(0, min([min(p) - 0.1 for p in dot_products])), -2)
        max_value = min(max(1, max([max(p) + 0.1 for p in dot_products])), 2)

        plt.scatter(dot_products[0], dot_products[1], c=colors[0], edgecolors='None', label=plot_labels[0], zorder=0,
                    rasterized=True)
        plt.scatter(dot_products[2], dot_products[3], c=colors[1], edgecolors='None', label=plot_labels[1], zorder=0,
                    rasterized=True)
        plt.gca().set_rasterization_zorder(1)
        plt.xlabel(axes_labels[0], fontsize=20)
        plt.ylabel(axes_labels[1], fontsize=20)
        plt.xlim(min_value, max_value)
        plt.ylim(min_value, max_value)
        plt.xticks(fontsize=15)
        plt.yticks(fontsize=15)
        plt.legend()
        plt.gca().set_aspect('equal', adjustable='box')
        plt.savefig(join(PATH, f'{name}.jpg'))
        plt.savefig(join(PATH, f'{name}.svg'))
        plt.close()

    def run(self):
        """Project both days on both axes, cut each at its last axis trial, join a and b, smooth, and plot."""
        products_dict = np.load(self.dict_path, allow_pickle=True)[()]
        if self.needs_week:
            relevant_days = [self.days[1], self.days[3]]
            keys = ['water', 'food']
        else:
            relevant_days = [day for day in self.days if day.name[-1] != 'b'][:2]
            keys = ['vector_1', 'vector_2']

        dot_products = []
        for day in relevant_days:
            day_products = products_dict[day.name]
            length_day = self.analyzer.day_length(day_products)
            axes = [day_products[key][:length_day] for key in keys]

            # Food day: continue with the start of session b used for the axis.
            ends = [np.array([])] * len(axes)
            day_b = self.find_b_session(day)
            if day_b is not None:
                dayb_products = products_dict[day_b.name]
                length_b = self.analyzer.day_length(dayb_products)
                ends = [products_dict[day_b.name][key][:length_b] for key in keys]

            axes = [np.concatenate([axis, end]) for axis, end in zip(axes, ends)]

            dot_products.extend([uniform_filter1d(axis, self.flat_parameter) for axis in axes])

        self.visualize(dot_products)


def main():
    """Plot the example mice: one of the hunger and thirst week and one of the food optogenetic week."""
    for mouse_p in [MOUSE2]:
        if 'needs_week' in mouse_p.keys():
            mouse = Mouse(mouse_p, mouse_p['needs_days'], mouse_p['needs_week'])
            BetweenDaysAxis(mouse, dict_name=DICT_NAME, needs_week=True).run()
            print(f'finished processing {mouse.name}')
    for mouse_p in [MOUSE_YP82]:
        if 'opto_food_week' in mouse_p.keys():
            mouse = Mouse(mouse_p, mouse_p['opto_food_days'], mouse_p['opto_food_week'])
            BetweenDaysAxis(mouse, dict_name=DICT_NAME, needs_week=False, is_water=False).run()
            print(f'finished processing {mouse.name}')


if __name__ == '__main__':
    main()
