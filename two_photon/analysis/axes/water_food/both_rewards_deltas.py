"""Measure how far a day moves along the axis of another day, with one reward or both.

The delta of a day is the mean projection over its first window minus the mean
over its last. Two settings are compared:

    hunger and thirst week  day 1 on the water axis (day 2) and day 3 on the
                            food axis (day 4). These days have both rewards, so only
                            the ITIs that follow the relevant reward are used, see below.
    optogenetic weeks       day 1 on the day-2 axis, for the water week and the
                            food week, cut where the mouse stopped consuming.

Days with both rewards: the ITIs of neutral trials are taken after active consumption
of the relevant reward (food: ate, food taste omission or problem; water: drank), and
kept through the neutral trials that follow, until any other trial comes (not eaten,
not drunk, the other reward...). They are taken again after the next active relevant
reward. Neutral trials before the first non-neutral trial are not taken.

Reads the projection dictionary built by create_dict_dot_product.py.
"""
import numpy as np
import matplotlib.pyplot as plt
from os.path import join
from scipy.stats import ttest_rel
from scipy.ndimage import uniform_filter1d

from core.config import *
from core.mouse import Mouse
from core.experiment_constants import ExperimentConstants
from analysis.axes.axes_analyzer import AxesAnalyzer

DICT_NAME = 'dot_products_dict.npy'
PATH = join(RESULTS_PATH, 'axes', 'water_food', 'axes_deltas_both_rewards', 'relevant_iti')
EDGE_FRACTION = 0.2  # start and end windows: 20% of the day's ITIs ...
MAX_EDGE_ITIS = 20  # ... but no more than 20 ITIs

NO_REWARD, FOOD, WATER, OTHER = 0, 1, 2, 3  # what a trial does to the ITIs after it: nothing (neutral), food, water, or stops them

plt.rcParams['svg.fonttype'] = 'none'


class BetweenDaysAxis(ExperimentConstants):
    """Delta of one mouse along the axis of another day."""

    def __init__(self, mouse, dict_name, needs_week, is_water=True, *args, **kwargs):
        ExperimentConstants.__init__(self, *args, **kwargs)
        self.mouse = mouse
        self.days = mouse.days
        self.week = mouse.week
        self.needs_week = needs_week
        self.is_water = is_water
        self.sec_hz = mouse.sec_hz
        self.flat_parameter = int(30 * self.sec_hz)
        self.analyzer = AxesAnalyzer(self.sec_hz)
        self.iti_size = self.analyzer.iti_slice
        self.dict_path = join(self.week.data_dir_path, 'axes', f'{self.mouse.name}_{dict_name}')

    def visualize_2_rewards(self, water, food):
        """Plot the water and the food projection of the hunger and thirst week, with the delta windows."""
        titles = ['day1 on day2 axis', 'day3 on day4 axis']
        colors = ['darkblue', 'darkred']

        plt.figure(figsize=[24, 12])
        plt.suptitle(f'{self.mouse.name} two rewards deltas', fontsize=30)

        for i, reward in enumerate([water, food]):
            plot, delta = reward
            value, window = delta
            plt.subplot(2, 1, i + 1)
            plt.title(f'{titles[i]}: {value}')
            plt.plot(plot, linewidth=3, color=colors[i])
            plt.axvline(x=window, color='black', linestyle='--')
            plt.axvline(x=len(plot) - window, color='black', linestyle='--')

        plt.savefig(join(PATH, f'{self.mouse.name}_two_rewards.jpg'))
        plt.close()

    def visualize_single_reward(self, dot_product, delta):
        """Plot the projection of an optogenetic week, with the delta windows."""
        if self.is_water:
            reward = 'water'
            color = 'darkblue'
        else:
            reward = 'food'
            color = 'darkred'

        plt.figure(figsize=[12, 12])
        plt.title(f'{self.mouse.name} {reward} day1 on day2 axis: {delta[0]}', fontsize=30)
        plt.plot(dot_product, linewidth=3, color=color)
        plt.axvline(x=delta[1], color='black', linestyle='--')
        plt.axvline(x=len(dot_product) - delta[1], color='black', linestyle='--')
        plt.savefig(join(PATH, f'{self.mouse.name}_{reward}.jpg'))
        plt.close()

    def find_delta(self, dot_product_original):
        """Return the mean of the first window minus the mean of the last, and the window length in frames."""
        dot_product = dot_product_original / np.mean(dot_product_original[:10 * self.iti_size])
        perc = min(int((len(dot_product) / self.iti_size) * EDGE_FRACTION), MAX_EDGE_ITIS)
        chunk = perc * self.iti_size

        start = dot_product[:chunk]
        end = dot_product[-chunk:]
        delta = np.mean(start) - np.mean(end)
        return delta, chunk

    def relevant_reward_trace(self, products_dict, day, key, reward):
        """Return the projection of a day with both rewards, with only the ITIs that follow the relevant reward.

        reward is FOOD or WATER. Food trials are ate, food taste omission and problem; water
        trials are drank. A neutral ITI is kept if the last non-neutral trial before it was a
        trial of the relevant reward. Any other trial (not eaten, not drunk, the other reward...)
        stops the ITIs until the next relevant trial, and neutral trials before the first
        non-neutral trial are not kept.
        """
        products = products_dict[day.name]
        trace = products[key]
        n_itis = len(trace) // self.iti_size
        relevant_trials = np.asarray(products['relevant_trials'])[:n_itis]

        trial_types = np.asarray(products['trials_type'])
        trial_reward = np.full(len(trial_types), OTHER)  # not_ate, not_drank, anything else: stops the ITIs
        trial_reward[trial_types == day.neutral] = NO_REWARD  # neutral trials change nothing
        trial_reward[(trial_types == day.ate) | (trial_types == day.omission_food_taste) |
                     (trial_types == day.problem)] = FOOD
        trial_reward[trial_types == day.drank] = WATER
        # What the last trial that is not neutral did, up to each trial.
        last_event_trial = np.maximum.accumulate(np.where(trial_reward != NO_REWARD, np.arange(len(trial_types)), 0))
        reward_so_far = trial_reward[last_event_trial]

        keep = reward_so_far[relevant_trials] == reward
        print(f'{self.mouse.name} {day.name}: {keep.sum()} of {n_itis} ITIs follow the '
              f'{"food" if reward == FOOD else "water"} reward')
        if not keep.any():
            raise ValueError(f'{self.mouse.name} {day.name}: no ITI follows the relevant reward')

        itis = np.asarray(trace[:n_itis * self.iti_size]).reshape(n_itis, self.iti_size)
        return itis[keep].reshape(-1)

    def run(self):
        """Compute and plot the delta(s) of the week; two for the hunger and thirst week, one otherwise."""
        products_dict = np.load(self.dict_path, allow_pickle=True)[()]
        if self.needs_week:
            axis_water = self.relevant_reward_trace(products_dict, self.days[0], 'water', WATER)
            delta_water = self.find_delta(axis_water)
            axis_food = self.relevant_reward_trace(products_dict, self.days[2], 'food', FOOD)
            delta_food = self.find_delta(axis_food)
            self.visualize_2_rewards([uniform_filter1d(axis_water, self.flat_parameter), delta_water],
                                     [uniform_filter1d(axis_food, self.flat_parameter), delta_food])
            return delta_water[0], delta_food[0]

        else:
            day_test = self.days[0].name
            length_day = self.analyzer.day_length(products_dict[day_test])
            axis_same_day = products_dict[day_test]['vector_2'][:length_day]
            delta = self.find_delta(axis_same_day)
            self.visualize_single_reward(uniform_filter1d(axis_same_day, self.flat_parameter), delta)
            return delta[0]


def summary_deltas(day1_2_axes, day3_4_axes, water_axes, food_axes):
    """Compare the hunger and thirst week deltas against the optogenetic week deltas, per reward.

    Every argument is {mouse name: delta}. The two groups of each plot are paired by mouse:
    a line joins the two dots of a mouse, and the test is paired.
    """
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    fig.suptitle('Summary axes delta in mix days', fontsize=16)

    pairs = [
        (day1_2_axes, water_axes, 'day1-2', 'water', 'water axes'),
        (day3_4_axes, food_axes, 'day3-4', 'food', 'food axes'),
    ]

    for ax, (dict_a, dict_b, label_a, label_b, title) in zip(axes, pairs):
        names = [name for name in dict_a if name in dict_b]
        left_out = sorted(set(dict_a).symmetric_difference(dict_b))
        if left_out:
            print(f'{title}: left out, they are in only one of the two groups: {left_out}')
        print(f'{title}: paired mice: {names}')
        data_a = np.array([dict_a[name] for name in names])
        data_b = np.array([dict_b[name] for name in names])
        means = [data_a.mean(), data_b.mean()]
        sems = [data_a.std() / np.sqrt(len(data_a)), data_b.std() / np.sqrt(len(data_b))]
        x = np.array([0, 1])
        colors = ['#4C72B0', '#DD8452']

        ax.bar(x, means, width=0.5, color=colors, alpha=0.85, edgecolor='white', zorder=2)
        ax.errorbar(x, means, yerr=sems, fmt='none', color='black', capsize=6, capthick=1.5, elinewidth=1.5, zorder=4)

        # One dot per mouse in each group, joined by a line to its dot in the other group.
        for value_a, value_b in zip(data_a, data_b):
            ax.plot(x, [value_a, value_b], color='#555555', linewidth=1, alpha=0.6, zorder=3)
        for xi, data in zip(x, [data_a, data_b]):
            ax.scatter(np.full(len(data), xi), data, color='#555555', s=30, zorder=5, alpha=0.8)

        _, p_val = ttest_rel(data_a, data_b)
        p_str = f'p = {p_val:.3f}' if p_val >= 0.001 else 'p < 0.001'
        y_max = max(data_a.max(), data_b.max())
        y_line = y_max * 1.1
        ax.plot([0, 1], [y_line, y_line], color='black', linewidth=1)
        ax.text(0.5, y_line * 1.02, p_str, ha='center', va='bottom', fontsize=10)

        ax.set_xticks(x)
        ax.set_xticklabels([label_a, label_b], fontsize=12)
        ax.set_title(title, fontsize=13)
        ax.set_ylabel('Delta (axis movement)', fontsize=11)
        ax.axhline(0, color='black', linewidth=0.8, linestyle='--', alpha=0.5)
        ax.spines[['top', 'right']].set_visible(False)

    plt.tight_layout()
    plt.savefig(join(PATH, 'same_mice_relevant_iti_summary_deltas.jpg'), dpi=150)
    plt.savefig(join(PATH, 'same_mice_relevant_iti_summary_deltas.svg'), dpi=150)
    plt.close()


def main():
    """Collect the deltas of the hunger and thirst week and of both optogenetic weeks, then plot the summary."""
    day1_2_axes = {}
    day3_4_axes = {}
    water_axes = {}
    food_axes = {}

    water_mice = [MOUSE_YP64, MOUSE_YP79, MOUSE_YP82, MOUSE_YP83, MOUSE_YP84, MOUSE_YP86]
    food_mice = [MOUSE_YP79, MOUSE_YP82, MOUSE_YP83, MOUSE_YP84, MOUSE_YP86]

    for mouse_p in water_mice:
        if 'needs_week' in mouse_p.keys():
            mouse = Mouse(mouse_p, mouse_p['needs_days'], mouse_p['needs_week'])
            process = BetweenDaysAxis(mouse, dict_name=DICT_NAME, needs_week=True)
            day_1_2, day_3_4 = process.run()
            day1_2_axes[mouse.name] = day_1_2
            if mouse_p in food_mice:
                day3_4_axes[mouse.name] = day_3_4
            print(f'finished processing {mouse.name}')
    for mouse_p in water_mice:
        if 'opto_water_week' in mouse_p.keys():
            mouse = Mouse(mouse_p, mouse_p['opto_water_days'], mouse_p['opto_water_week'])
            process = BetweenDaysAxis(mouse, dict_name=DICT_NAME, needs_week=False)
            water_axes[mouse.name] = process.run()
            print(f'finished processing {mouse.name}')
    for mouse_p in food_mice:
        if 'opto_food_week' in mouse_p.keys():
            mouse = Mouse(mouse_p, mouse_p['opto_food_days'], mouse_p['opto_food_week'])
            process = BetweenDaysAxis(mouse, dict_name=DICT_NAME, needs_week=False, is_water=False)
            food_axes[mouse.name] = process.run()
            print(f'finished processing {mouse.name}')
    summary_deltas(day1_2_axes, day3_4_axes, water_axes, food_axes)


if __name__ == '__main__':
    main()
