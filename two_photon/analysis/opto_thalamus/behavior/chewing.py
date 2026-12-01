"""Chewing movements of the opto food week, a control day against the opto day.

Only trials recorded while the light was on are taken, to see whether the light itself
causes movements.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from os.path import join
from scipy.stats import ttest_1samp

from core.config import *
from core.mouse import Mouse
from core.experiment_constants import ExperimentConstants

plt.rcParams['svg.fonttype'] = 'none'

MICE = OPTO_MICE
DAYS = 'opto_food_days'
WEEK = 'opto_food_week'

PATH = join(RESULTS_PATH, 'opto_thalamus', 'opto_behavior')
DAY_LABELS = ['control', 'opto']

SEC_PRE_REWARD = 2  # seconds of the trace kept before the consumption onset
SEC_SEARCH_START = 1  # the movement is searched from one second into the trace, just before consumption
SEC_END_CUT = 3  # left out: the trials differ in length, so the last frames average fewer trials


class ChewingMovements(ExperimentConstants):
    """Chewing movement of one mouse, one value per day."""

    def __init__(self, mouse, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.mouse = mouse
        self.days = self.mouse.days
        self.sec_hz = mouse.sec_hz
        self.frames_pre_reward = int(self.sec_hz * SEC_PRE_REWARD)
        self.frames_search_start = int(self.sec_hz * SEC_SEARCH_START)
        self.frames_end_cut = int(self.sec_hz * SEC_END_CUT)

    def find_relevant_ate_trials(self, day, ate_index):
        """The trials of one day the mouse ate in while the light was on."""
        day_data = day.load_data_dict()
        light_trials = np.where(day_data['cues'] == day.opto_trigger_signal)[0]
        return [t for t in ate_index if light_trials[0] < t < light_trials[-1]]

    def align_by_reward_food(self, dict_onsets, movements, trials):
        """Mean movement trace of the given trials, aligned to the consumption onset of each one."""
        index = dict_onsets['ate_index']
        onsets_reward = dict_onsets['reward_ate']
        movements_aligned_to_ate = []
        for i_trial, trial in enumerate(index):
            if trial in trials:
                onset = onsets_reward[i_trial]
                movements_aligned_to_ate.append(movements[trial][onset - self.frames_pre_reward:])
        return pd.DataFrame(movements_aligned_to_ate).mean(axis=0)

    def mean_chewing_movements(self, data):
        """Mean movement of the chewing bout, between the drops before and after the strongest movement."""
        max_movement_index = self.frames_search_start + np.argmax(
            data[self.frames_search_start:-self.frames_end_cut])
        start_movement = self.frames_search_start + np.argmin(
            data[self.frames_search_start:max_movement_index])
        end_movement = max_movement_index + np.argmin(data[max_movement_index:-self.frames_end_cut])
        return data[start_movement:end_movement].mean()

    def analyze_day(self, day, dict_onsets):
        """Chewing movement of one day."""
        movements_trials = day.main_analyzer.find_movement_trials(day)
        ate_trials = self.find_relevant_ate_trials(day, dict_onsets['ate_index'])
        aligned_rewards = self.align_by_reward_food(dict_onsets, movements_trials, ate_trials)
        return self.mean_chewing_movements(aligned_rewards)

    def run(self):
        """Chewing movement of the second control day and of the opto day."""
        dict_onsets = np.load(join(self.mouse.week.data_dir_path, 'food_consumption_onsets.npy'),
                              allow_pickle=True)[()]
        # Video analysis is heavier, so only the second control day is compared to the opto day
        relevant_days = [day for day in self.days if day.name[-1] != 'b'][1:]
        return [self.analyze_day(day, dict_onsets[day.name]) for day in relevant_days]


def summary_normalized(mice_movements):
    """Chewing of the opto day as a ratio of the control day, over the mice."""
    mean_chew = [mouse[1] / mouse[0] for mouse in mice_movements]
    test_chew = round(ttest_1samp(mean_chew, 1)[1], 3)

    means = [1, np.mean(mean_chew)]
    sems = [0, np.std(mean_chew) / np.sqrt(len(mean_chew))]

    plt.figure(figsize=(15, 7))
    plt.suptitle(f'Summary opto-food chewing movements: {test_chew}')
    plt.bar(DAY_LABELS, means, color=['gray', 'darkred'], yerr=sems, capsize=5)
    for ratio in mean_chew:
        plt.plot(DAY_LABELS, [1, ratio], color='black')

    plt.savefig(join(PATH, 'summary_normalized_opto_food_chewing.jpg'))
    plt.savefig(join(PATH, 'summary_normalized_opto_food_chewing.svg'))
    plt.close()


def main():
    """Chewing movement of every opto mouse that has a food week."""
    movements = []
    for mouse_dict in MICE:
        if DAYS not in mouse_dict.keys():
            continue
        mouse = Mouse(mouse_dict, mouse_dict[DAYS], mouse_dict[WEEK])
        movements.append(ChewingMovements(mouse).run())
        print(f'Processed {mouse.name}')
    summary_normalized(movements)


if __name__ == '__main__':
    main()
