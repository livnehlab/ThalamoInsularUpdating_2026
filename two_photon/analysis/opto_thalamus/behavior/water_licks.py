"""Licking behaviour of the opto water week, the control days against the opto day.

Only trials recorded while the light was on are taken, to see whether the light itself
changes the licking.
"""
import numpy as np
import pandas as pd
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
GRID = (1, 3)  # subplot rows and columns of the summary figures
MEASURE_TITLES = ['reward lick rate', 'anticipatory licking', 'licking duration']

SEC_BIN = 0.5  # licks are counted in half second bins
SEC_RESPONSE_WINDOW = 2  # seconds averaged from the reward onset onwards


class WaterLicks(ExperimentConstants):
    """Licking measures of one mouse, one value per day."""

    def __init__(self, mouse, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.mouse = mouse
        self.days = self.mouse.days
        self.sec_hz = mouse.sec_hz
        self.main_analyzer = MainAnalyzer(self.sec_hz)
        self.bin_size = int(self.sec_hz * SEC_BIN)
        self.frames_pre_trial = self.main_analyzer.frames_pre_trial
        self.frames_reward_delivery = self.main_analyzer.frames_pre_trial + self.main_analyzer.cue_frames
        self.frames_response_window = int(self.sec_hz * SEC_RESPONSE_WINDOW)

    def reward_response_lick_rate(self, dict_onsets, lick_rate, relevant_trials):
        """Lick rate of every trial in the window following its reward onset."""
        index = dict_onsets['drank_index']
        onsets_reward = dict_onsets['reward_drank']
        reward_lick_rate = []
        relevant_trials_onsets = [onsets_reward[i] for i, trial in enumerate(index) if trial in relevant_trials]
        for i_trial in range(len(relevant_trials)):
            onset = int(relevant_trials_onsets[i_trial] / self.bin_size)
            trial_lick_rate = lick_rate[i_trial][onset: onset + int(self.frames_response_window / self.bin_size)]
            reward_lick_rate.append(trial_lick_rate.mean())
        return reward_lick_rate

    def find_lick_rate(self, licks):
        """Lick rate of every trial in licks per second, in bins."""
        bin_duration = self.bin_size / self.sec_hz

        df = pd.DataFrame(licks)
        trimmed_cols = (df.shape[1] // self.bin_size) * self.bin_size
        arr = df.iloc[:, :trimmed_cols].to_numpy()

        binned = arr.reshape(arr.shape[0], -1, self.bin_size)
        lick_rate = np.nansum(binned, axis=2) / bin_duration

        return lick_rate

    def find_anticipatory_licks(self, licks):
        """Number of licks of every trial between the cue and the water."""
        sum_licks = []
        for trial in licks:
            trial_lick = np.array(trial[self.frames_pre_trial: self.frames_reward_delivery])
            sum_licks.append(sum(trial_lick))
        return sum_licks

    def find_licking_duration(self, licks):
        """Frames between the first and the last lick of every trial, from the cue onwards."""
        duration_licks = []
        for trial in licks:
            licks_locations = self.frames_pre_trial + np.where(np.array(trial[self.frames_pre_trial:]) == 1)[0]
            duration_licks.append(licks_locations[-1] - licks_locations[0])
        return duration_licks

    def analyze_day(self, day, dict_onsets):
        """The licking measures of one day, over the trials the mouse drank in while the light was on."""
        day_data = day.load_data_dict()
        opto_trials = np.where(day_data['cues'] == day.opto_trigger_signal)[0]
        relevant_index = [t for t in dict_onsets['drank_index'] if opto_trials[0] < t < opto_trials[-1]]
        licks = [day_data['water_licks'][t] for t in relevant_index]

        lick_rate = self.find_lick_rate(licks)
        reward_response_lick_rate = self.reward_response_lick_rate(dict_onsets, lick_rate, relevant_index)
        anticipatory_licking = self.find_anticipatory_licks(licks)
        licking_duration = self.find_licking_duration(licks)

        return reward_response_lick_rate, anticipatory_licking, licking_duration

    def run(self):
        """The mean of every measure on every day of the week."""
        dict_onsets = np.load(join(self.mouse.week.data_dir_path, 'water_licks_onsets.npy'), allow_pickle=True)[()]
        days_data = [self.analyze_day(day, dict_onsets[day.name]) for day in self.days]
        return [[np.mean(day[measure]) for day in days_data] for measure in range(len(MEASURE_TITLES))]


def main():
    """Licking measures of every opto mouse that has a water week."""
    measures = [[] for _ in MEASURE_TITLES]
    for mouse_dict in MICE:
        if DAYS not in mouse_dict.keys():
            continue
        mouse = Mouse(mouse_dict, mouse_dict[DAYS], mouse_dict[WEEK])
        for measure, mouse_measure in zip(measures, WaterLicks(mouse).run()):
            measure.append(mouse_measure)
        print(f'Processed {mouse.name}')
    summary_normalized(measures, MEASURE_TITLES, GRID, 'Summary opto-water licks behavior normalized',
                       join(PATH, 'summary_opto_water_behavior_normalized.jpg'))


if __name__ == '__main__':
    main()
