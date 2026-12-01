"""Lick rasters of one mouse, for its thirsty day and its hungry day.

Sits in behavior/, one of the analysis folders built on core/. Draws one figure
per day, with a panel for each cue type, marking every water lick, every food
lick and the reward onset on the trial they belong to.
"""
import numpy as np
import pandas as pd
from os.path import join
import matplotlib.pyplot as plt

from core.config import *
from core.mouse import Mouse
from core.experiment_constants import ExperimentConstants

MICE = ALL_MICE
DAYS = 'needs_days'
WEEK = 'needs_week'

# Keeps the text of the saved svg editable instead of flattening it into paths
plt.rcParams['svg.fonttype'] = 'none'

# Position of the two plotted days inside the needs week
THIRST_DAY = 0
HUNGER_DAY = 2

# Codes written into the raster, then coloured by RASTER_COLORS
WATER_LICK = 1
FOOD_LICK = 2
REWARD = 4

RASTER_COLORS = {
    WATER_LICK: '#1B4F72',
    FOOD_LICK: '#f70707',
    REWARD: '#17cf48'
}

# A lick lasts a single frame and a reward onset is a single point, both too thin
# to see at this figure size, so each is widened before being drawn
LICK_WIDTH_FRAMES = 3
REWARD_WIDTH_FRAMES = 4

TRIAL_SEC = 16  # seconds kept from each trial, up to the gate opening and the pellet falling down

XTICKS_INTERVAL_FRAMES = 60  # one tick per 60 frames of the recording
N_YTICKS = 5
FIG_SIZE = (20, 20)


class LicksRaster(ExperimentConstants):
    """The licks of one mouse, gathered into a raster per cue type and plotted."""

    def __init__(self, mouse, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.mouse = mouse
        self.sec_hz = mouse.sec_hz
        self.dict_onsets = np.load(join(mouse.week.data_dir_path, 'rewards_indexes_onsets.npy'),
                                   allow_pickle=True)[()]

    def plot_raster(self, licks_summary, title):
        """Draw the panels of one day and return the figure.

        licks_summary holds one entry per cue type, each a list of trials with the
        lick and reward codes already written into their frames.
        """
        titles = ['water', 'food', 'neutral']

        fig, axes = plt.subplots(nrows=len(titles), ncols=1, figsize=FIG_SIZE)
        plt.suptitle(title, fontsize=24)

        for i, panel_title in enumerate(titles):
            data = pd.DataFrame(licks_summary[i]).values
            ax = axes[i]
            ax.set_title(panel_title, fontsize=20)

            rows, cols = data.shape

            for value, color in RASTER_COLORS.items():
                y, x = np.where(data == value)
                ax.scatter(x, y, color=color, s=10, marker='s')

            ax.set_xlabel('Time (index)', fontsize=15)
            ax.set_ylabel('Trial', fontsize=15)
            ax.set_xlim(0, cols)
            ax.set_ylim(rows, 0)
            ax.set_xticks(np.arange(0, cols, XTICKS_INTERVAL_FRAMES))
            ax.set_yticks(np.linspace(0, rows, N_YTICKS))
            ax.tick_params(labelsize=12, length=4)
            ax.axvline(x=self.sec_hz * self.sec_pre_trial, color='gray', linewidth=1)
            ax.axvline(x=self.sec_hz * (self.sec_pre_trial + self.cue_duration), color='gray', linewidth=1)

        plt.tight_layout()
        return fig

    def visualize_licks(self, licks_scatters):
        """Save the raster of the thirsty day and of the hungry day."""
        day1, day2 = licks_scatters

        fig = self.plot_raster(day1, f'thirsty {self.mouse.name}')
        fig.savefig(join(RESULTS_PATH, 'behavior', 'licks_rasters', f'thirsty_{self.mouse.name}.svg'))
        plt.close(fig)

        fig = self.plot_raster(day2, f'hungry {self.mouse.name}')
        fig.savefig(join(RESULTS_PATH, 'behavior', 'licks_rasters', f'hungry_{self.mouse.name}.svg'))
        plt.close(fig)

    def individual_licks(self, trial):
        """One trial of licks, reduced to the onset of each lick and widened for the plot.

        A lick held over several frames is kept only from its first frame, so that
        one long lick does not read as several separate ones.
        """
        new_trial = np.zeros(len(trial), dtype=int)
        licks = np.where(np.array(trial) == 1)[0]
        first_licks = np.array([i for i in licks if i - 1 not in licks])
        widened_licks = np.hstack([first_licks + offset for offset in range(LICK_WIDTH_FRAMES)])
        all_indexes = [i for i in set(widened_licks) if i < len(new_trial)]
        new_trial[all_indexes] = 1
        return new_trial

    def process_licks(self, day, day_i):
        """The licks of one day, as one raster array per cue type.

        Trials classified as a problem are dropped. The water and the food licks
        of a trial are summed into a single array, and the reward onset of that
        trial is marked over them. Neutral trials carry no reward, so they are
        returned with the licks alone.
        """
        cue_signals = [day.fluid_signal, day.pellet_signal, day.neutral_signal]
        trial_frames = self.sec_hz * TRIAL_SEC

        data_dict = day.load_data_dict()
        cues = data_dict['cues']
        classification = data_dict['trials_classification']
        water_licks = data_dict['water_licks']
        food_licks = data_dict['pellet_licks']

        licks_summary = []
        for cue in cue_signals:
            trials_index = [i for i in np.where(cues == cue)[0] if classification[i] != day.problem]
            water_trials = [self.individual_licks(water_licks[i][:trial_frames]) for i in trials_index]
            food_trials = [self.individual_licks(food_licks[i][:trial_frames]) for i in trials_index]
            summary = [water_trials[i] + (food_trials[i] * FOOD_LICK) for i in range(len(water_trials))]
            if cue == day.fluid_signal:
                reward_index = self.dict_onsets[f'day_{day_i + 1}']['index_drank']
                reward_onsets = self.dict_onsets[f'day_{day_i + 1}']['onsets_drank']
            elif cue == day.pellet_signal:
                reward_index = self.dict_onsets[f'day_{day_i + 1}']['index_ate_full']
                reward_onsets = self.dict_onsets[f'day_{day_i + 1}']['onsets_ate_full']
            else:
                licks_summary.append(summary)
                continue

            for i, v in enumerate(trials_index):
                if v in reward_index:
                    reward_location = reward_onsets[reward_index.index(v)]
                    summary[i][reward_location:reward_location + REWARD_WIDTH_FRAMES] = REWARD

            licks_summary.append(summary)
        return licks_summary

    def run(self):
        """Gather the licks of the thirsty and the hungry day, and plot them."""
        days = self.mouse.days
        licks_scatters = [self.process_licks(days[day], day) for day in [THIRST_DAY, HUNGER_DAY]]
        self.visualize_licks(licks_scatters)


def main():
    """Draw the lick rasters of every mouse that took part in the needs experiment."""
    for mouse_dict in MICE:
        if DAYS in mouse_dict:
            mouse = Mouse(mouse_dict, mouse_dict[DAYS], mouse_dict[WEEK])
            process = LicksRaster(mouse)
            process.run()
            print(f'finished {mouse.name}')


if __name__ == '__main__':
    main()
