"""Pupil during the inter trial intervals of the opto water week, the control day against the opto day.

The delta of a day is the pupil of the neutral trials before the light against the ones
after it.
"""
import numpy as np
import matplotlib.pyplot as plt
from os.path import join
from scipy.stats import ttest_rel

from core.config import *
from core.mouse import Mouse
from core.experiment_constants import ExperimentConstants

plt.rcParams['svg.fonttype'] = 'none'

# Mice whose videos are of good enough quality
MICE = [MOUSE_YP64, MOUSE_YP81, MOUSE_YP83, MOUSE_YP84, MOUSE_YP86]
DAYS = 'opto_water_days'

PATH = join(RESULTS_PATH, 'opto_thalamus', 'opto_behavior')
DAY_LABELS = ['control', 'opto']

SEC_ITI_WINDOW = 3  # seconds at the end of a trial the pupil is taken from
MIN_VALID_FRAMES = 5  # frames a window needs to hold a pupil measurement in
MIN_TRIALS = 5  # trials a day needs on both sides of the light for its delta to be used
N_ITI_TRIALS = 9  # trials taken before the light and after it
N_TRIALS_AFTER_LIGHT = 6  # trials skipped after the light goes off


class ItiPupilDelta(ExperimentConstants):
    """Pupil delta of one mouse, on the control day and on the opto day."""

    def __init__(self, mouse, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.mouse = mouse
        # Only the second control day is compared to the opto day
        relevant_days = [day for day in mouse.days if day.name[-1] != 'b']
        self.control_day = relevant_days[1]
        self.opto_day = relevant_days[2]
        self.sec_hz = mouse.sec_hz
        self.frames_iti_window = int(self.sec_hz * SEC_ITI_WINDOW)

    def iti_pupil(self, pupil_trials, trials):
        """Mean pupil at the end of every trial that holds enough measurements."""
        windows = [pupil_trials[trial][-self.frames_iti_window:] for trial in trials]
        return [np.nanmean(window) for window in windows if sum(~np.isnan(window)) > MIN_VALID_FRAMES]

    def analyze_pupil(self, day, start, end):
        """Mean pupil of the trials before the light and of the trials after it."""
        pupil_trials = np.load(
            join(day.data_dir_path, 'pupil_trials.npy'), allow_pickle=True)[()]['filtered_trials']
        return self.iti_pupil(pupil_trials, start), self.iti_pupil(pupil_trials, end)

    def find_relevant_neutral(self, day):
        """Neutral trials the mouse did not lick in, before the light and after it."""
        day_data = day.load_data_dict()
        trials_type = day_data['trials_classification']
        water_licks = day_data['water_licks']
        food_licks = day_data['pellet_licks']
        neutral_trials = np.where((trials_type == day.neutral) | (trials_type == day.neutral_between_light))[0]
        relevant_trials = [i for i in neutral_trials
                           if sum(water_licks[i][-self.frames_iti_window:]) == 0
                           and sum(food_licks[i][-self.frames_iti_window:]) == 0]

        all_opto_timing = np.where(trials_type == day.opto_trigger)[0]
        start_trials = [i for i in relevant_trials if i < all_opto_timing[0]][-N_ITI_TRIALS:]
        end_trials = [i for i in relevant_trials
                      if i > all_opto_timing[-1] + N_TRIALS_AFTER_LIGHT][:N_ITI_TRIALS]
        return start_trials, end_trials

    def day_analysis(self, day):
        """Pupil delta of one day, or None when too few trials are left on either side."""
        start_trials, end_trials = self.find_relevant_neutral(day)
        start_iti, end_iti = self.analyze_pupil(day, start_trials, end_trials)
        if len(start_iti) < MIN_TRIALS or len(end_iti) < MIN_TRIALS:
            return None
        return np.nanmean(start_iti) - np.nanmean(end_iti)

    def run(self):
        """The deltas of the control day and of the opto day."""
        return self.day_analysis(self.control_day), self.day_analysis(self.opto_day)


def visualize_summary(mice):
    """Pupil delta of every mouse, the control day against the opto day."""
    deltas = [np.nanmean([mouse[day] for mouse in mice]) for day in range(len(DAY_LABELS))]
    sems = [np.nanstd([mouse[day] for mouse in mice]) / np.sqrt(len(mice)) for day in range(len(DAY_LABELS))]
    ttest = ttest_rel([mouse[0] for mouse in mice], [mouse[1] for mouse in mice])[1]

    plt.figure(figsize=[20, 15])
    plt.suptitle(f'Summary pupil deltas - water, p-{round(ttest, 3)}')

    plt.bar(DAY_LABELS, deltas, color=['darkgray', 'darkred'])
    plt.errorbar([0, 1], deltas, yerr=sems, fmt='none', color='black',
                 capsize=6, capthick=1.5, elinewidth=1.5)

    for mouse in mice:
        plt.scatter(DAY_LABELS, mouse, color='black')
        plt.plot(DAY_LABELS, mouse, color='black')

    plt.savefig(join(PATH, 'summary_water_itis_deltas_with_filter.jpg'))
    plt.close()


def main():
    """Pupil deltas of every mouse with good videos, on the water week."""
    mice_deltas = []
    for mouse_dict in MICE:
        mouse = Mouse(mouse_dict, mouse_dict[DAYS])
        control_delta, opto_delta = ItiPupilDelta(mouse).run()
        if control_delta is not None and opto_delta is not None:
            mice_deltas.append([control_delta, opto_delta])
        print(f'finished {mouse.name}')
    visualize_summary(mice_deltas)


if __name__ == '__main__':
    main()
