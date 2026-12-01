"""Food onsets of the cell types week.

Sits in consumption_dicts/. Works on the food day alone, finding for every kind
of food trial the first lick after the cue and the frame the food was taken, and
saves them per week as food_onsets.npy.
"""
import numpy as np
from os.path import join

from core.config import *
from core.mouse import Mouse
from core.main_analyzer import MainAnalyzer
from core.experiment_constants import ExperimentConstants

MICE = CELL_TYPES_MICE
WEEK_TYPE = 'cell_types_week'
DAYS = 'cell_types_days'

# The food day of the week, the only day this script works on.
FOOD_DAY = 1

# Seconds from the start of a trial to the onset of the cue, the baseline kept
# before it.
SEC_TO_CUE = 2

# Seconds from the start of a trial to the delivery of the reward: the baseline
# kept before the cue, plus the cue itself.
SEC_TO_REWARD = 4


class FoodOnsets(ExperimentConstants):
    """The food onsets of one mouse, taken from the food day of its week."""

    def __init__(self, mouse, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.mouse = mouse
        self.day = self.mouse.days[FOOD_DAY]
        self.week = mouse.week
        self.sec_hz = mouse.sec_hz
        self.main_analyzer = MainAnalyzer(self.sec_hz)

    def process_food(self, index, licks, increases, last_reward=False):
        """The onsets of one set of trials: the first lick and the reward frame.

        Trials the mouse consumed are dated by their pellet increase. Omission
        trials have no increase, so last_reward is passed instead: only the
        trials before it are kept, on the grounds that the mouse was still
        expecting food, and their reward frame comes from the first lick after
        it was due.
        """
        if not last_reward:
            relevant_index = [i for i in index if increases[i]]
        else:
            relevant_index = [i for i in index if i < last_reward]

        if not last_reward:
            reward_onset = [increases[i] for i in relevant_index]
        else:
            reward_onset = []

        first_lick = []
        for i in relevant_index:
            licks_trial = np.where(np.array(licks[i]) > 0)[0]
            cue_licks = [lick for lick in licks_trial if lick > self.sec_hz * SEC_TO_CUE]
            if len(cue_licks) > 0:
                first_lick.append(cue_licks[0])
            else:
                first_lick.append(self.sec_hz * SEC_TO_REWARD)

            if last_reward:
                reward_licks = [lick for lick in licks_trial if lick > self.sec_hz * SEC_TO_REWARD]
                if len(reward_licks) > 0:
                    reward_onset.append(reward_licks[0])
                else:
                    reward_onset.append(self.sec_hz * SEC_TO_REWARD)
        return relevant_index, first_lick, reward_onset

    def run(self):
        """Collect every kind of food trial of the day and save them together."""
        dict_path = join(self.week.data_dir_path, 'food_onsets.npy')

        day_data = self.day.load_data_dict()
        trials_classification = day_data['trials_classification']
        increases, _ = self.main_analyzer.load_increase(self.day, day_data)
        ate_trials = np.where(trials_classification == self.day.ate)[0]
        ate_and_omission_trials = np.where(
            (trials_classification == self.day.ate) | (trials_classification == self.day.omission_food_taste))[0]
        omission_food_trials = np.where(trials_classification == self.day.omission_pellet)[0]
        surprise_food_trials = np.where(trials_classification == self.day.surprise_pellet)[0]
        licks = day_data['pellet_licks']

        ate_index, first_ate, reward_ate = self.process_food(ate_trials, licks, increases)
        all_ate_index, all_first_ate, all_reward_ate = self.process_food(ate_and_omission_trials, licks, increases)
        surprise_index, first_surprise, reward_surprise = self.process_food(surprise_food_trials, licks, increases)
        omission_index, first_omission, reward_omission = self.process_food(
            omission_food_trials, licks, increases, ate_and_omission_trials[-1])

        dict_licks_onsets = {
            'ate_index': ate_index,
            'first_ate': first_ate,
            'reward_ate': reward_ate,
            'omission_index': omission_index,
            'first_omission': first_omission,
            'reward_omission': reward_omission,
            'surprise_index': surprise_index,
            'first_surprise': first_surprise,
            'reward_surprise': reward_surprise,
            'all_ate_index': all_ate_index,
            'first_all_ate': all_first_ate,
            'reward_all_ate': all_reward_ate
        }
        np.save(dict_path, dict_licks_onsets)


def main():
    """Find the food onsets of every mouse of the cell types week."""
    for mouse_dict in MICE:
        if WEEK_TYPE in mouse_dict:
            mouse = Mouse(mouse_dict, mouse_dict[DAYS], mouse_dict[WEEK_TYPE])
            process = FoodOnsets(mouse)
            process.run()
            print(f'finished {mouse.name}')


if __name__ == '__main__':
    main()
