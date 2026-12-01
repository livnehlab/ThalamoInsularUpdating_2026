"""The share of cells in each response group, per day, across the mice.

Reads the groups saved by classify_cells.py and plots, for every day of the week, the mean
percentage of every group over the mice, with each mouse as a line.
"""
import numpy as np
from os.path import join
import matplotlib.pyplot as plt

from core.config import *
from core.mouse import Mouse
from core.experiment_constants import ExperimentConstants

plt.rcParams['svg.fonttype'] = 'none'

MICE = OPTO_MICE
REWARDS = ('water', 'food')

PATH = join(RESULTS_PATH, 'opto_thalamus', 'cell_types', 'group_percent')
GROUPS = ['similar', 'not_similar', 'no_response']


class GroupsPercent(ExperimentConstants):
    """The group percentages of one mouse."""

    def __init__(self, mouse, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.mouse = mouse
        self.week_data = mouse.week.data_dir_path

    def run(self):
        """The percentage of every group, one list per day."""
        groups_dict = np.load(join(self.week_data, 'cell_types', 'cell_types_omission.npy'), allow_pickle=True)[()]

        days_values = []
        for i_day in range(3):
            day_groups = groups_dict[f'day_{i_day + 1}']
            n_cells = sum(len(day_groups[cell_group]) for cell_group in GROUPS)
            days_values.append([len(day_groups[cell_group]) / n_cells * 100 for cell_group in GROUPS])

        print(f'finished data processing {self.mouse.name}')
        return days_values


def visualize_percent(mice, reward):
    """One bar plot per day: the mean and error of every group over the mice, each mouse a line."""
    titles = ['Control1', 'Control2', 'Opto']

    plt.figure(figsize=[24, 18])
    plt.suptitle(f'Percent groups {reward}', fontsize=30)

    for i in range(3):
        mice_day = [m[i] for m in mice]
        mice_groups_mean = [np.mean([m[g] for m in mice_day]) for g in range(len(GROUPS))]
        mice_groups_sem = [
            np.std([m[g] for m in mice_day]) / np.sqrt(len(mice_day)) for g in range(len(GROUPS))]

        plt.subplot(3, 1, i + 1)
        plt.title(titles[i], fontsize=20)
        plt.bar(GROUPS, mice_groups_mean, color=['darkblue', 'lightblue', 'darkred'],
                yerr=mice_groups_sem, capsize=8, error_kw={'elinewidth': 2, 'ecolor': 'black'})
        for mouse in mice_day:
            plt.plot(GROUPS, mouse, color='gray', alpha=0.5)

    plt.savefig(join(PATH, f'groups_percent_{reward}.jpg'))
    plt.savefig(join(PATH, f'groups_percent_{reward}.svg'))
    plt.close()


def main():
    """Plot the group percentages of the mice of the optogenetic inhibition experiments, for both rewards."""
    for reward in REWARDS:
        week_type = f'opto_{reward}_week'
        days = f'opto_{reward}_days'
        all_percents = []
        for mouse_dict in MICE:
            # YP84 has no omission trials in the water week
            if reward == 'water' and mouse_dict == MOUSE_YP84:
                continue
            if week_type in mouse_dict.keys():
                mouse = Mouse(mouse_dict, mouse_dict[days], mouse_dict[week_type])
                all_percents.append(GroupsPercent(mouse).run())
        visualize_percent(all_percents, reward)


if __name__ == '__main__':
    main()
