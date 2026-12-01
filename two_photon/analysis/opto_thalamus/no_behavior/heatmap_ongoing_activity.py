"""Heatmap of the ongoing activity through the light, the control day against the opto day.

The cells of each day are sorted by their own activity in the first minutes of the light.
"""
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from os.path import join

from core.config import *
from core.mouse import Mouse
from core.visualizer import Visualizer
from analysis.opto_thalamus.opto_analyzer import OptoAnalyzer

MICE = OPTO_MICE
DAYS = 'opto_no_behavior_days'
WEEK = 'opto_no_behavior_week'

PATH = join(RESULTS_PATH, 'opto_thalamus', 'heatmaps', 'no_behavior')
PLOT_TITLES = ['control by control', 'opto by opto']

MIN_AFTER_START = 2  # minutes from the light onset the cells are sorted by
MIN_TICKS_INTERVAL = 5  # minutes between the ticks of the heatmap axis


class OptoNoBehaviorHeatmap(Visualizer):
    """Heatmaps of one mouse, comparing the ongoing activity of its two days."""

    def __init__(self, mouse, *args, **kwargs):
        super().__init__(mouse.sec_hz, *args, **kwargs)
        self.mouse = mouse
        self.control_day = mouse.days[0]
        self.opto_day = mouse.days[1]
        self.opto_analyzer = OptoAnalyzer(self.sec_hz)

    def create_heatmap(self, plots, opto_frames):
        """The two heatmaps of one mouse, with the light onsets marked on them."""
        plt.figure(figsize=[18, 6])
        plt.suptitle(f'{self.mouse.name} opto effect heatmap')
        color = sns.diverging_palette(255, 10, sep=120, n=100, as_cmap=True)

        for i, plot in enumerate(plots):
            edge_value = min(plot.max().max() * 0.4, abs(plot.min().min() * 0.4))

            plt.subplot(round(len(plots) / 2), 2, i + 1)
            plt.title(PLOT_TITLES[i])
            sns.heatmap(plot, cmap=color, vmin=-edge_value, vmax=edge_value)
            for frame in opto_frames:
                plt.axvline(x=frame, linewidth=1, color='green', linestyle='--')

            number_of_steps = np.arange(0, plot.shape[1] + 1, MIN_TICKS_INTERVAL * 60)
            plt.xticks(number_of_steps,
                       np.arange(0, len(number_of_steps) * MIN_TICKS_INTERVAL, MIN_TICKS_INTERVAL))

        plt.subplots_adjust(hspace=0.5)
        plt.savefig(join(PATH, f'{self.mouse.name}_opto_effect_heatmap.jpg'))
        plt.close()

    def opto_effect_comparison(self, control_data, opto_data, opto_frames, stop):
        """Sort each day by its own activity, and plot the two together."""
        smoothed_control = self.opto_analyzer.smooth_df_bl_sub(control_data, opto_frames[0])
        smoothed_opto = self.opto_analyzer.smooth_df_bl_sub(opto_data, opto_frames[0])

        sorted_opto = self.sorting_by_opto_frame(smoothed_opto, opto_frames[0], stop)
        sorted_control_by_control = self.sorting_by_opto_frame(smoothed_control, opto_frames[0], stop)

        self.create_heatmap([sorted_control_by_control, sorted_opto], opto_frames)

    def sorting_by_opto_frame(self, main_plot, start, stop):
        """Sort the cells of main_plot by their mean over the window."""
        mean_values = main_plot.iloc[:, start: stop].mean(axis=1)
        sorted_df1 = main_plot.assign(mean=mean_values).sort_values('mean')
        sorted_df1 = sorted_df1.drop('mean', axis=1)
        return sorted_df1

    def run(self):
        """Build the heatmaps of the mouse."""
        opto_frames = np.load(join(self.opto_day.data_dir_path, 'opto_data', 'opto_frames.npy'))
        opto_data = self.opto_analyzer.load_day_data(self.opto_day, opto_frames)
        control_data = self.opto_analyzer.load_day_data(self.control_day, opto_frames)

        # The data is binned into one column per second before it is sorted and plotted
        opto_frames_adapted = [int(frame / self.sec_hz) for frame in opto_frames]
        stop = opto_frames_adapted[0] + MIN_AFTER_START * 60

        self.opto_effect_comparison(control_data, opto_data, opto_frames_adapted, stop)


def main():
    """Build the heatmaps of every mouse that has an opto no behavior week."""
    for mouse_dict in MICE:
        if WEEK in mouse_dict.keys():
            mouse = Mouse(mouse_dict, mouse_dict[DAYS])
            OptoNoBehaviorHeatmap(mouse).run()
            print(f'finished processing {mouse.name} opto no behavior')


if __name__ == '__main__':
    main()
