"""Lick rasters of the cell types experiment.

Draws one raster per mouse for the thirsty day and one for the hungry day. Each
row is a trial and the trials are grouped by type: rewarded, omission and
surprise. Lick onsets and the reward onset are marked. Part of
responses_types/behavior.
"""
import numpy as np
import pandas as pd
from os.path import join
import matplotlib.pyplot as plt

from core.config import *
from core.mouse import Mouse
from core.visualizer import Visualizer
from analysis.responses_types.classification.cell_types_analyzer import CellTypesAnalyzer

plt.rcParams['svg.fonttype'] = 'none'

DAYS = 'cell_types_days'
WEEK = 'cell_types_week'

MAX_TRIALS = 200
REWARD_FRAMES = 4
GATE_SEC = 16  # gate opening, end of the trial window


class LicksRaster(Visualizer):
    """Builds and saves the lick rasters of one mouse."""

    def __init__(self, mouse, *args, **kwargs):
        super().__init__(mouse.sec_hz, *args, **kwargs)
        self.mouse = mouse

    def plot_raster(self, day, title):
        """Plot the trials of one day, one row per trial, grouped by trial type."""
        trial_labels = ['Reward', 'Omission', 'Surprise']
        color_map = {
            1: '#1B4F72',
            4: '#17cf48'
        }

        n_trials = [len(trial) for trial in day]
        df = pd.concat([pd.DataFrame(t) for t in day]).reset_index(drop=True).replace(0, np.nan)
        data = df.values
        rows, cols = data.shape

        # Trial boundaries and labels
        cumulative = np.cumsum(n_trials)
        y_centers = [sum(n_trials[:i]) + n_trials[i] / 2 for i in range(len(n_trials))]

        fig, ax = plt.subplots(figsize=(20, 10))
        plt.title(title, fontsize=25)

        # Shade regions for each trial type
        colors = ['lightblue', '#f4c37c', '#dddddd']
        y_bottom = 0
        for i, height in enumerate(n_trials):
            y_top = y_bottom + height
            ax.axhspan(y_bottom, y_top, color=colors[i], alpha=0.3)
            y_bottom = y_top

        # Plot the lick and reward events
        for value, color in color_map.items():
            y, x = np.where(data == value)
            ax.scatter(x, y, color=color, s=10, marker='s')

        # Separate the trial types
        for yline in cumulative[:-1]:
            ax.axhline(y=yline, color='black', lw=1)

        ax.set_yticks(y_centers)
        ax.set_yticklabels(trial_labels)
        ax.set_xlim(0, cols)
        ax.set_ylim(rows, 0)
        self.set_xticks(cols)
        ax.set_xlabel('Time (s)', fontsize=20)
        ax.set_ylabel('Trial Type', fontsize=20)
        ax.tick_params(labelsize=12, length=4)

        plt.tight_layout()

    def visualize_licks(self, licks_scatters):
        """Save the rasters of the thirsty and the hungry day."""
        day1, day2 = licks_scatters

        self.plot_raster(day1, f'Thirsty {self.mouse.name}')
        plt.savefig(join(RESULTS_PATH, 'cell_types', 'licks_rasters', f'thirsty_{self.mouse.name}.svg'))
        plt.close()

        self.plot_raster(day2, f'Hungry {self.mouse.name}')
        plt.savefig(join(RESULTS_PATH, 'cell_types', 'licks_rasters', f'hungry_{self.mouse.name}.svg'))
        plt.close()

    def process_licks(self, day):
        """Return the lick trials of one day, one list per trial type.

        Water or food day is decided by whether the water cue appears. The
        reward onset of each rewarded and surprise trial is marked with 4.
        """
        data_dict = day.load_data_dict()
        cues = data_dict['cues'][:MAX_TRIALS]
        classification = data_dict['trials_classification'][:MAX_TRIALS]

        if day.fluid_signal in cues:
            licks = data_dict['water_licks']
            trials_type = [day.fluid_signal, day.omission_fluid_signal, day.surprise_fluid_signal]
            dict_onsets = np.load(join(self.mouse.week.data_dir_path, 'licks_onsets.npy'), allow_pickle=True)[()]

        else:
            licks = data_dict['pellet_licks']
            trials_type = [day.pellet_signal, day.omission_pellet_signal, day.surprise_pellet_signal]
            dict_onsets = np.load(join(self.mouse.week.data_dir_path, 'food_onsets.npy'), allow_pickle=True)[()]

        licks_summary = []
        for trial in trials_type:
            trials_index = [i for i in np.where(cues == trial)[0] if classification[i] != day.problem]
            licks_trials = [CellTypesAnalyzer.individual_licks(licks[i][:self.sec_hz * GATE_SEC]) for i in trials_index]
            if trial in [day.omission_fluid_signal, day.omission_pellet_signal]:
                licks_summary.append(licks_trials)
                continue
            elif trial in [day.surprise_fluid_signal, day.surprise_pellet_signal]:
                index = dict_onsets['surprise_index']
                onsets = dict_onsets['reward_surprise']
            elif trial == day.fluid_signal:
                index = dict_onsets['drank_index']
                onsets = dict_onsets['reward_drank']
            else:
                index = dict_onsets['ate_index']
                onsets = dict_onsets['reward_ate']

            for i, v in enumerate(trials_index):
                if v in index:
                    reward_location = onsets[index.index(v)]
                    licks_trials[i][reward_location:reward_location + REWARD_FRAMES] = 4

            licks_summary.append(licks_trials)
        return licks_summary

    def run(self):
        """Build and save the rasters of the thirsty and the hungry day."""
        days = self.mouse.days
        licks_scatters = [self.process_licks(days[day]) for day in [0, 1]]
        self.visualize_licks(licks_scatters)


def main():
    """Plot the lick rasters of every mouse of the cell types experiment."""
    for mouse_path in CELL_TYPES_MICE:
        mouse = Mouse(mouse_path, mouse_path[DAYS], mouse_path[WEEK])
        process = LicksRaster(mouse)
        process.run()
        print(f'finished {mouse.name}')


if __name__ == '__main__':
    main()
