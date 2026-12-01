"""Licking bouts of the opto water week, the control days against the opto day.

Only trials recorded while the light was on are taken, to see whether the light itself
changes the licking.
"""
import numpy as np
import matplotlib.pyplot as plt
from os.path import join

from core.config import *
from core.mouse import Mouse
from core.main_analyzer import MainAnalyzer
from core.experiment_constants import ExperimentConstants
from analysis.opto_thalamus.behavior.behavior_analyzer import summary_normalized

plt.rcParams['svg.fonttype'] = 'none'

MICE = OPTO_MICE
DAYS = 'opto_water_days'
WEEK = 'opto_water_week'

PATH = join(RESULTS_PATH, 'opto_thalamus', 'opto_behavior')
GRID = (2, 1)  # subplot rows and columns of the summary figures
MEASURE_TITLES = ['number of bouts', 'bouts length']

# Trials the thresholds are taken from: the start of the session, before the illumination
# the bouts are then looked for in
N_TRIALS_THRESH = 20
SEC_FIRST_LICKS = 1  # seconds after the water arrives the lick rate is counted over
STD_RATE_THRESH = 3  # standard deviations below the mean rate of those trials
STD_BOUTS_GAP = 2  # standard deviations above the mean interval between two licks
MIN_LICKS_BOUT = 5  # licks a segment needs to count as a bout


class WaterBouts(ExperimentConstants):
    """Licking bouts of one mouse, one value per day."""

    def __init__(self, mouse, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.mouse = mouse
        self.days = self.mouse.days
        self.sec_hz = mouse.sec_hz
        self.main_analyzer = MainAnalyzer(self.sec_hz)
        self.frames_reward_delivery = self.main_analyzer.frames_pre_trial + self.main_analyzer.cue_frames
        self.frames_first_licks = int(self.sec_hz * SEC_FIRST_LICKS)

    def find_bouts_gaps(self, licks_for_thresh):
        """The gap that separates two bouts, and the lowest lick rate a bout can hold."""
        lick_times = [np.where(np.array(trial) == 1)[0] for trial in licks_for_thresh]
        first_trials_lick_rate = [
            np.sum((trial > self.frames_reward_delivery) &
                   (trial < self.frames_reward_delivery + self.frames_first_licks))
            for trial in lick_times]
        thresh_lick_rate = np.mean(first_trials_lick_rate) - STD_RATE_THRESH * np.std(first_trials_lick_rate)
        ilis = np.concatenate([np.diff(trial) for trial in lick_times])
        bouts_gap = int(np.mean(ilis) + STD_BOUTS_GAP * np.std(ilis))
        return bouts_gap, thresh_lick_rate

    def found_bouts(self, licks_for_thresh, licks):
        """Length of every bout of every trial, in licks."""
        bouts_gap, thresh_lick_rate = self.find_bouts_gaps(licks_for_thresh)
        lick_times = [np.where(np.array(trial) == 1)[0] for trial in licks]
        all_trial_bouts = []
        for trial in lick_times:
            split_points = np.where(np.diff(trial) > bouts_gap)[0] + 1
            trial_bouts = []
            for segment in np.split(trial, split_points):
                if len(segment) < MIN_LICKS_BOUT:
                    continue
                duration_sec = (segment[-1] - segment[0]) / self.sec_hz
                if len(segment) / duration_sec >= thresh_lick_rate:
                    trial_bouts.append(len(segment))
            all_trial_bouts.append(trial_bouts)
        return all_trial_bouts

    def analyze_day(self, day, dict_onsets):
        """Mean number of bouts per trial and mean bout length of one day."""
        day_data = day.load_data_dict()
        opto_trials = np.where(day_data['cues'] == day.opto_trigger_signal)[0]
        relevant_index = [t for t in dict_onsets['drank_index'] if opto_trials[0] < t < opto_trials[-1]]
        licks_for_thresh = [day_data['water_licks'][t] for t in dict_onsets['drank_index'][:N_TRIALS_THRESH]]
        licks = [day_data['water_licks'][t] for t in relevant_index]

        bouts_length = self.found_bouts(licks_for_thresh, licks)
        # A trial without bouts counts as no bouts, and is left out of the mean length
        n_all_bouts = np.mean([len(trial) for trial in bouts_length])
        mean_length = np.nanmean([np.mean(trial) for trial in bouts_length])
        return n_all_bouts, mean_length

    def run(self):
        """The two measures on every day of the week."""
        dict_onsets = np.load(join(self.mouse.week.data_dir_path, 'water_licks_onsets.npy'), allow_pickle=True)[()]
        days_data = [self.analyze_day(day, dict_onsets[day.name]) for day in self.days]
        return [[day[measure] for day in days_data] for measure in range(len(MEASURE_TITLES))]


def main():
    """Licking bouts of every opto mouse that has a water week."""
    measures = [[] for _ in MEASURE_TITLES]
    for mouse_dict in MICE:
        if DAYS not in mouse_dict.keys():
            continue
        mouse = Mouse(mouse_dict, mouse_dict[DAYS], mouse_dict[WEEK])
        for measure, mouse_measure in zip(measures, WaterBouts(mouse).run()):
            measure.append(mouse_measure)
        print(f'Processed {mouse.name}')
    summary_normalized(measures, MEASURE_TITLES, GRID, 'Summary opto-water bouts normalized',
                       join(PATH, 'summary_opto_water_bouts_normalized.jpg'))


if __name__ == '__main__':
    main()