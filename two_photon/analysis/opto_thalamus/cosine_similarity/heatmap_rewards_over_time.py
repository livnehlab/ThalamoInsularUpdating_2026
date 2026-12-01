"""Heatmap of the reward responses of the opto week, one row per cell and one column per trial.

The responses are the ones the cosine similarity is taken from, drawn as they are.
"""
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from os.path import join
from scipy.ndimage import uniform_filter1d
from matplotlib.colors import TwoSlopeNorm

from core.config import *
from core.mouse import Mouse
from core.experiment_constants import ExperimentConstants

plt.rcParams['svg.fonttype'] = 'none'

MICE = OPTO_MICE
REWARDS = ('water', 'food')

PATH = join(RESULTS_PATH, 'opto_thalamus', 'cosine_similarity', 'heatmaps')

SMOOTHING_WINDOW = 2  # trials the responses are smoothed over
N_TRIALS_SORT = 20  # trials at the start of the day the cells are sorted by


class RewardsResponsesHeatmaps(ExperimentConstants):
    """Heatmap of the reward responses of one mouse, one subplot per day."""

    def __init__(self, mouse, reward, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.mouse = mouse
        self.week = self.mouse.week
        self.reward = reward

    def visualize(self, days_data):
        """One heatmap per day, the cells of each one sorted by their start."""
        plt.figure(figsize=[30, 24])
        plt.suptitle(f'{self.mouse.name} responses heatmap', fontsize=30)

        for i, day_data in enumerate(days_data):
            plt.subplot(len(days_data), 1, i + 1)
            plt.title(f'day{i + 1}', fontsize=25)
            min_value = np.percentile(day_data.to_numpy(), 8)
            max_value = np.percentile(day_data.to_numpy(), 90)
            norm = TwoSlopeNorm(vmin=min_value, vcenter=0, vmax=max_value)
            color = sns.diverging_palette(255, 10, sep=90, n=150, as_cmap=True)
            img = plt.imshow(day_data, cmap=color, norm=norm, aspect='auto',
                             interpolation='nearest', rasterized=True)
            plt.colorbar(img)
            plt.yticks([])

        plt.savefig(join(PATH, f'{self.mouse.name}_{self.reward}_heatmap.jpg'))
        plt.close()

    def sort_cells(self, pv_df):
        """The cells of one day, ordered by their mean response over the first trials."""
        mean_values = pv_df.iloc[:, :N_TRIALS_SORT].mean(axis=1)
        sorted_df = pv_df.assign(mean=mean_values).sort_values('mean')
        return sorted_df.drop('mean', axis=1)

    def run(self):
        """Draw the days of the week, leaving out second sessions of the same date."""
        days = [day for day in self.mouse.days if day.name[-1] != 'b']
        dict_responses = np.load(
            join(self.week.data_dir_path, 'dict_mean_responses_per_trial.npy'), allow_pickle=True)[()]

        responses = [dict_responses[f'day{i + 1}_reward'] for i in range(len(days))]
        smoothed_responses = [pd.DataFrame([uniform_filter1d(cell, SMOOTHING_WINDOW) for cell in day_responses])
                              for day_responses in responses]
        sorted_responses = [self.sort_cells(day_responses) for day_responses in smoothed_responses]

        self.visualize(sorted_responses)
        print(f'finished data processing {self.mouse.name}')


def main():
    """Draw the heatmaps of every opto mouse, for both rewards."""
    for reward in REWARDS:
        days = f'opto_{reward}_days'
        week = f'opto_{reward}_week'
        for mouse_dict in MICE:
            if week in mouse_dict.keys():
                mouse = Mouse(mouse_dict, mouse_dict[days], mouse_dict[week])
                RewardsResponsesHeatmaps(mouse, reward).run()


if __name__ == '__main__':
    main()
