"""Photometry signal around the injection, control vs. opto, for Figure 1k.

Uses the photometry comparison of one mouse per injection: YP95 with Exendin-4
and YP96 with NaCl. Keeps the signal from 4 minutes before the injection to 10
minutes after it, with the baseline (6-9 min) mean subtracted from each day.
Saves the two line plots as jpgs.
"""
import numpy as np
from os import listdir
from os.path import join
import matplotlib.pyplot as plt
from data_import import import_ppd
from scipy.ndimage import uniform_filter1d

from configurations import *
from process_photometry_data import process_photometry_data
FRAME_RATE = 40

SMOOTHING = True

INJECTION_MIN = 10  # minute of the recording at which the injection is given
PRE_MIN = 4         # shown before the injection
POST_MIN = 10       # shown after the injection

BASELINE_MIN = (6, 9)  # baseline window of the original delta, minutes of the recording

FIGURE_MICE = [(YP95, 'Exe4'), (YP96, 'NaCl')]


class ComparePhotometry:
    """Compare one mouse's control vs. opto photometry signal for a given
    condition (injection type or hunger state)."""

    def __init__(self, mouse, condition, smoothing):
        self.mouse = mouse
        self.condition = condition
        self.smoothing = smoothing
        self.mouse_name = mouse['name']
        self.frame_rate = FRAME_RATE

    def subtract_baseline(self, signal):
        """The signal minus its mean over the baseline window (as in the delta in summary.py)."""
        start, end = (self.frame_rate * 60 * m for m in BASELINE_MIN)
        return signal - np.mean(signal[start:end])

    def window(self, signal):
        """The signal from PRE_MIN before the injection to POST_MIN after it, and its time in minutes from the injection."""
        start = self.frame_rate * 60 * (INJECTION_MIN - PRE_MIN)
        end = self.frame_rate * 60 * (INJECTION_MIN + POST_MIN)
        signal = signal[start:end]
        return signal, np.arange(len(signal)) / (60 * self.frame_rate) - PRE_MIN

    def visualize_plots(self, control, opto, time):
        """Plot one mouse's control vs. opto signal around the injection, with the
        baseline (6-9 min) and test (10-15 min) windows shaded, and save it as a jpg."""
        plt.figure(figsize=(30, 8))
        plt.suptitle(f'{self.mouse_name} - {self.condition}', fontsize=16)

        plt.plot(time, control, linewidth=3, color='gray')
        plt.plot(time, opto, linewidth=3, color='darkred')

        plt.axvline(x=0, color='black', linestyle='--')
        plt.axvspan(BASELINE_MIN[0] - INJECTION_MIN, BASELINE_MIN[1] - INJECTION_MIN, color='dodgerblue', alpha=0.15)
        plt.axvspan(10 - INJECTION_MIN, 15 - INJECTION_MIN, color='orange', alpha=0.15)
        plt.xticks(np.arange(-PRE_MIN, POST_MIN + 1, 2))
        plt.xlabel('Minutes from injection')

        plt.savefig(join(FIG_PATH, f'1k_{self.condition}.jpg'))
        plt.close()

    def analyze_day(self, day):
        """Load and process one day's ('control' or 'opto') photometry
        recording: denoise, correct for bleaching/motion, and for opto days
        drop the first 2 min of signal. Optionally smooth, trim to 30 min,
        then z-score."""
        day_path = join(BASE_PATH, self.mouse['name'], self.mouse[self.condition][day])
        data_path = [join(day_path, f) for f in listdir(day_path) if f.endswith('.ppd')][0]
        data = import_ppd(data_path, low_pass=None, high_pass=None)
        signal = process_photometry_data(data, correct_bleaching=True, motion=True)
        if day == 'opto':
            signal = signal[self.frame_rate * 60 * 2:]
        if self.smoothing:
            signal = uniform_filter1d(signal, FRAME_RATE * 60)

        # Only 30 minutes
        signal = signal[:self.frame_rate * 60 * 30]

        # z-score based on the whole (trimmed) day
        return (signal - np.mean(signal)) / np.std(signal)

    def analyze(self):
        """Plot control vs. opto around the injection."""
        control, time = self.window(self.subtract_baseline(self.analyze_day('control')))
        opto, _ = self.window(self.subtract_baseline(self.analyze_day('opto')))
        self.visualize_plots(control, opto, time)


def main():
    """Save the line plots of Figure 1k: YP95 with Exendin-4 and YP96 with NaCl."""
    for mouse, condition in FIGURE_MICE:
        ComparePhotometry(mouse, condition, SMOOTHING).analyze()
        print(f'Finished processing {mouse["name"]} {condition}')


if '__main__' == __name__:
    main()
