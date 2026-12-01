"""Visualizer, the plotting helpers shared by the analysis scripts.

Part of core/. Classes that plot inherit from it, or keep one as
self.visualizer.
"""

import numpy as np
import matplotlib.pyplot as plt

from .experiment_constants import ExperimentConstants


class Visualizer(ExperimentConstants):
    """Plotting helpers shared by the analysis scripts.

    Converts the trial timing kept in seconds by ExperimentConstants into the
    frame counts the plots work in, using the frame rate of the recording.
    """

    def __init__(self, sec_hz, *args, sec_pre_trial=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.sec_hz = sec_hz
        if sec_pre_trial is not None:
            self.sec_pre_trial = sec_pre_trial
        self.frames_pre_trial = int(self.sec_hz * self.sec_pre_trial)
        self.cue_duration_frames = int(self.sec_hz * self.cue_duration)

    def set_xticks(self, len_plot, x_lines=None, intervals=60):
        """Label the x axis in seconds instead of frames.

        x_lines holds the frames to place zero at, and only its first entry is
        used. An empty list puts zero at the first frame, while None falls back
        to the baseline kept before the trial.
        """
        x_spaces = int(intervals / self.sec_hz)
        if x_lines:
            zero_sec = int(x_lines[0] / self.sec_hz)
        elif isinstance(x_lines, list):
            zero_sec = 0
        else:
            zero_sec = self.sec_pre_trial
        number_of_steps = np.arange(0, len_plot + 1, intervals)
        plt.xticks(number_of_steps, np.arange(-zero_sec, len(number_of_steps) * x_spaces - zero_sec, x_spaces))

    def plot_scatter(self, pair, days_names, title, colors='black', additional_title=None, include_slope=None):
        """Scatter the values of one day against another, with a fitted line.

        pair holds the two days being compared, and days_names labels the axes.
        Both axes are squared around zero so the comparison is symmetric, and the
        correlation is written into the title.
        """
        if len(pair[0]) > 0 and len(pair[1]) > 0:
            corr = round(np.corrcoef(pair[0], pair[1])[0, 1], 3)
            plt.scatter(pair[0], pair[1], c=colors)
            x_array = np.array(pair[0])
            y_array = np.array(pair[1])
            slope, intercept = np.polyfit(x_array, y_array, 1)
            plt.plot(x_array, slope * x_array + intercept, '--', color='red')

            plt.xlabel(days_names[0], size=20)
            plt.ylabel(days_names[1], size=20)
            max_value = max([max(pair[0]), max(pair[1]), abs(min(pair[0])), abs(min(pair[1]))])
            plt.xlim(-max_value, max_value)
            plt.ylim(-max_value, max_value)
            plt.axvline(x=0, linewidth=1, color='black', linestyle='-')
            plt.axhline(y=0, linewidth=1, color='black', linestyle='-')
            plt.gca().set_aspect('equal', adjustable='box')
            if additional_title:
                plt.title(f'{title}: {corr} {additional_title}', size=20)
            elif include_slope:
                plt.title(f'{title}: {corr}, slope: {round(slope, 2)}', size=20)
            else:
                plt.title(f'{title}: {corr}', size=20)
        else:
            plt.title(title, size=20)

    def plot_histogram_percentages(self, modulation_index, label, color, y_value, n_cells, n_bins=20):
        """Histogram of modulation index values, as a percentage of n_cells.

        The bins are fixed between -1 and 1 so that histograms of different
        groups can be overlaid, and y_value fixes the y limit for the same
        reason. Returns the percentage held by each bin.
        """
        if len(modulation_index) == 0:
            return None
        stable_bins = np.linspace(-1, 1, n_bins + 1, endpoint=True)
        counts, bins = np.histogram(modulation_index, bins=stable_bins)
        percentages = counts / n_cells * 100
        plt.bar(bins[:-1], percentages, width=np.diff(bins), align='edge', alpha=0.5, label=label,
                color=color)
        if y_value is not None:
            plt.ylim(0, y_value)
        plt.xlim(-1.1, 1.1)
        return percentages
