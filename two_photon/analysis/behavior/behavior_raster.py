"""Event rasters of one mouse, for its thirsty day and its hungry day.

Sits in behavior/, one of the analysis folders built on core/. Draws one figure
per day, with a panel for the water cue and a panel for the food cue, marking the
delivery of the reward, the moment the mouse took it and the beam break under the
pellet on the trial they belong to.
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
DELIVERY = 1
REWARD_TAKEN = 2
BEAM_BREAK_DOWN = 3

RASTER_COLORS = {
    DELIVERY: '#fa0505',
    REWARD_TAKEN: '#17cf48',
    BEAM_BREAK_DOWN: '#13c1e8'
}

# Every event is a single point, too thin to see at this figure size, so each one
# is drawn four frames wide
MARKER_WIDTH_FRAMES = 4

XTICKS_INTERVAL_FRAMES = 60  # one tick per 60 frames of the recording
N_YTICKS = 5
FIG_SIZE = (20, 20)


class BehaviorRaster(ExperimentConstants):
    """The reward events of one mouse, gathered into a raster per cue and plotted."""

    def __init__(self, mouse, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.mouse = mouse
        self.sec_hz = mouse.sec_hz
        self.dict_onsets = np.load(join(mouse.week.data_dir_path, 'rewards_indexes_onsets.npy'),
                                   allow_pickle=True)[()]

    def plot_raster(self, events_summary, title):
        """Draw the panels of one day and return the figure.

        events_summary holds one entry per cue, each a list of trials with the event
        codes already written into their frames.
        """
        titles = ['Water', 'Food']

        fig, axes = plt.subplots(nrows=len(titles), ncols=1, figsize=FIG_SIZE)
        plt.suptitle(title, fontsize=24)

        for i, panel_title in enumerate(titles):
            data = pd.DataFrame(events_summary[i]).values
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

    def visualize_rasters(self, events_scatters):
        """Save the raster of the thirsty day and of the hungry day."""
        day1, day2 = events_scatters

        fig = self.plot_raster(day1, f'Thirsty {self.mouse.name}')
        fig.savefig(join(RESULTS_PATH, 'behavior', 'behavior_rasters', f'thirsty_{self.mouse.name}.svg'))
        plt.close(fig)

        fig = self.plot_raster(day2, f'Hungry {self.mouse.name}')
        fig.savefig(join(RESULTS_PATH, 'behavior', 'behavior_rasters', f'hungry_{self.mouse.name}.svg'))
        plt.close(fig)

    def process_events(self, day, day_i):
        """The reward events of one day, as one raster array per cue.

        Trials classified as a problem are dropped. Every trial is marked with the
        delivery of its reward and, when the mouse took it, with the moment it did.
        Food trials also carry the beam break under the pellet.
        """
        cue_signals = [day.fluid_signal, day.pellet_signal]

        data_dict = day.load_data_dict()
        cues = data_dict['cues']
        classification = data_dict['trials_classification']
        pellet_y = data_dict['pellet_y']

        events_summary = []
        for cue in cue_signals:
            trials_index = [i for i in np.where(cues == cue)[0] if classification[i] != day.problem]
            summary = np.zeros((len(trials_index), pd.DataFrame(pellet_y).shape[1]))
            if cue == day.fluid_signal:
                reward_index = self.dict_onsets[f'day_{day_i + 1}']['index_drank']
                reward_onsets = self.dict_onsets[f'day_{day_i + 1}']['onsets_drank']
                cue_end = self.sec_hz * (self.sec_pre_trial + self.cue_duration)
                onsets_delivery = [cue_end] * len(trials_index)
            else:
                reward_index = self.dict_onsets[f'day_{day_i + 1}']['index_ate_full']
                reward_onsets = self.dict_onsets[f'day_{day_i + 1}']['onsets_ate_full']
                onsets_delivery = [np.where(np.array(pellet_y[i]) > 0)[0][0] for i in trials_index]

            for i in range(len(trials_index)):
                summary[i][onsets_delivery[i]:onsets_delivery[i] + MARKER_WIDTH_FRAMES] = DELIVERY

            for i, v in enumerate(trials_index):
                if v in reward_index:
                    reward_location = reward_onsets[reward_index.index(v)]
                    summary[i][reward_location:reward_location + MARKER_WIDTH_FRAMES] = REWARD_TAKEN

            if cue == day.pellet_signal:
                bb_down_runs = [d['bb_down'] for d in day.load_inputs_dict_per_run()[0]]
                bb_down_trials = [item for sublist in bb_down_runs for item in sublist]
                bb_down_frames = []
                for t in bb_down_trials:
                    frames = np.where(np.array(t) == 1)[0]
                    if len(frames) > 0:
                        bb_down_frames.append(frames[0])
                    else:
                        bb_down_frames.append(None)

                for i, v in enumerate(trials_index):
                    if bb_down_frames[v] is not None:
                        summary[i][bb_down_frames[v]:bb_down_frames[v] + MARKER_WIDTH_FRAMES] = BEAM_BREAK_DOWN

            events_summary.append(summary)
        return events_summary

    def run(self):
        """Gather the events of the thirsty and the hungry day, and plot them."""
        days = self.mouse.days
        events_scatters = [self.process_events(days[day], day) for day in [THIRST_DAY, HUNGER_DAY]]
        self.visualize_rasters(events_scatters)


def main():
    """Draw the behaviour rasters of every mouse that took part in the needs experiment."""
    for mouse_dict in MICE:
        if DAYS in mouse_dict:
            mouse = Mouse(mouse_dict, mouse_dict[DAYS], mouse_dict[WEEK])
            process = BehaviorRaster(mouse)
            process.run()
            print(f'finished {mouse.name}')


if __name__ == '__main__':
    main()
