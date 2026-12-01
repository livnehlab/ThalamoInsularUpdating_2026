import numpy as np
from os import listdir
from os.path import join
import matplotlib.pyplot as plt
from data_import import import_ppd
from scipy.stats import ttest_rel
plt.rcParams['svg.fonttype'] = 'none'

from configurations import *
from process_photometry_data import process_photometry_data
FRAME_RATE = 40


class ComparePhotometry:
    """Compare one mouse's control vs. opto photometry signal for a given
    condition (injection type or hunger state)."""

    def __init__(self, mouse, condition):
        self.mouse = mouse
        self.condition = condition
        self.mouse_name = mouse['name']
        self.frame_rate = FRAME_RATE

    def find_delta(self, signal):
        """Test-window (10-15 min) mean minus baseline-window (6-9 min) mean."""
        baseline = np.mean(signal[self.frame_rate * 60 * 6: self.frame_rate * 60 * 9])
        test = np.mean(signal[self.frame_rate * 60 * 10: self.frame_rate * 60 * 15])
        return test - baseline

    def analyze_day(self, day):
        """Load and process one day's ('control' or 'opto') photometry
        recording: denoise, correct for bleaching/motion, and for opto days
        drop the first 2 min of signal. Trim to 30 min, then z-score.
        Returns (signal, delta)."""
        day_path = join(BASE_PATH, self.mouse['name'], self.mouse[self.condition][day])
        data_path = [join(day_path, f) for f in listdir(day_path) if f.endswith('.ppd')][0]
        data = import_ppd(data_path, low_pass=None, high_pass=None)
        signal = process_photometry_data(data, correct_bleaching=True, motion=True)
        if day == 'opto':
            signal = signal[self.frame_rate * 60 * 2:]

        # Only 30 minutes
        signal = signal[:self.frame_rate * 60 * 30]

        # z-score based on the whole (trimmed) day
        signal = (signal - np.mean(signal)) / np.std(signal)
        delta = self.find_delta(signal)
        return signal, delta

    def analyze(self):
        """Compare control vs. opto for this mouse: process both days and
        sign-correct both deltas together so a positive delta
        always means the same direction of change (flips both control and
        opto if control's delta is negative)."""
        _, control_delta = self.analyze_day('control')
        _, opto_delta = self.analyze_day('opto')

        if control_delta < 0:
            control_delta *= -1
            opto_delta *= -1

        return control_delta, opto_delta


def summary(mice, condition):
    """Plot control vs. opto delta signal across all mice for one condition.
    Paired t-test (one-tailed). mice is a list of
    (control_delta, opto_delta) tuples, as returned by analyze()."""
    control = [m[0] for m in mice]
    opto = [m[1] for m in mice]

    ttest_raw = round(ttest_rel(control, opto)[1] / 2, 3)  # one-tailed

    x_labels = ['control', 'opto']
    x_pos = [0, 1]

    plt.figure(figsize=(15, 8))
    plt.suptitle(f'Summary - {condition}', fontsize=16)

    sem_control = np.std(control) / np.sqrt(len(control))
    sem_opto = np.std(opto) / np.sqrt(len(opto))

    ax1 = plt.subplot(1, 1, 1)
    ax1.set_title(f'full signal: p={ttest_raw}')
    ax1.bar(x_pos, [np.mean(control), np.mean(opto)], color=['gray', 'darkred'], width=0.5,
            yerr=[sem_control, sem_opto], capsize=8, error_kw={'linewidth': 2, 'ecolor': 'black'})
    for mouse in mice:
        ax1.plot(x_pos, [mouse[0], mouse[1]], color='black', alpha=0.5, linewidth=0.8)
        ax1.scatter(x_pos, [mouse[0], mouse[1]], color='black', s=20, zorder=5)
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(x_labels)
    ax1.set_ylabel('Delta signal')

    plt.tight_layout()
    plt.savefig(join(FIG_PATH, f'FINAL_summary_{condition}.jpg'))
    plt.close()


def main():
    """Run the photometry comparison for each condition/mouse, then save the
    group summary plot per condition."""
    for condition in ['NaCl', 'CCK', 'Exe4', 'saline', 'hunger']:
        deltas = []
        for mouse in [YP95, YP96, YP97, YP100, YP101]:
            deltas.append(ComparePhotometry(mouse, condition).analyze())
            print(f'Finished processing {mouse["name"]} {condition}')
        summary(deltas, condition)


if '__main__' == __name__:
    main()
