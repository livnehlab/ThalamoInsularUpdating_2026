"""Food consumption onsets of the opto food week.

Sits in consumption_dicts/. For every day, finds the trials in which the mouse
took the pellet and the omission trials it still went for, with the first lick
and the frame the food was reached, and saves them per week as
food_consumption_onsets.npy.
"""
import numpy as np
from os.path import join

from core.config import *
from core.mouse import Mouse
from core.experiment_constants import ExperimentConstants
from core.main_analyzer import MainAnalyzer

MICE = OPTO_MICE
WEEK_TYPE = 'opto_food_week'
DAYS = 'opto_food_days'

# Seconds from the start of a trial to the delivery of the reward: the baseline
# kept before the cue, plus the cue itself.
SEC_TO_REWARD = 4

# Seconds at the end of a trial left out when looking for licks.
SEC_IGNORED_AT_END = 2


class FoodConsumptionOnsets(ExperimentConstants):
    """The consumption onsets of one mouse, for every day of its week."""

    def __init__(self, mouse, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.mouse = mouse
        self.days = mouse.days
        self.week = mouse.week
        self.sec_hz = mouse.sec_hz
        self.main_analyzer = MainAnalyzer(self.sec_hz)

    def process_food(self, day):
        """The consumed and omitted trials of one day, with their onsets.

        A consumed trial is dated by its pellet increase, an omission trial by
        the first lick after the reward. The opto trials are converted back to
        their regular types first, so both kinds are counted together.
        """
        day_data = day.load_data_dict()
        trials_classification = self.main_analyzer.change_to_regular_opto_trials(
            day, day_data['trials_classification'])
        ate_trials = np.where((trials_classification == day.ate) |
                              (trials_classification == day.omission_food_taste))[0]
        increases, _ = self.main_analyzer.load_increase(day, day_data)
        licks = day_data['pellet_licks']
        reward_frame = self.sec_hz * SEC_TO_REWARD

        ate_index = [i for i in ate_trials if increases[i]]
        reward_onset = [increases[i] for i in ate_index]

        omission_index = [i for i in np.where(trials_classification == day.omission_pellet)[0]
                          if i < ate_index[-1]
                          or sum(licks[i][reward_frame: -self.sec_hz * SEC_IGNORED_AT_END]) > 0]

        first_lick = []
        for i in ate_index:
            all_licks_trial = [lick for lick in np.where(np.array(licks[i]) == 1)[0] if lick > self.sec_hz * 2]
            if len(all_licks_trial) == 0:
                first_lick.append(increases[i])
            else:
                first_lick.append(all_licks_trial[0])

        first_lick_omission = []
        reward_omission = []
        for i in omission_index:
            all_licks_trial = [lick for lick in np.where(np.array(licks[i]) == 1)[0] if lick > self.sec_hz * 2]
            first_lick_omission.append(all_licks_trial[0])

            licks_trial = [lick for lick in np.where(np.array(licks[i]) > 0)[0] if lick > reward_frame]
            if len(licks_trial) == 0:
                reward_omission.append(reward_frame)
            else:
                reward_omission.append(licks_trial[0])

        return ate_index, first_lick, reward_onset, omission_index, first_lick_omission, reward_omission

    def run(self):
        """Collect every day of the week and save them as one dictionary."""
        dict_path = join(self.week.data_dir_path, 'food_consumption_onsets.npy')
        licking_dict = {}
        for day in self.days:
            ate_index, first_ate, reward_ate, omission_index, first_omission, reward_omission = self.process_food(day)

            day_licks_onsets = {
                'ate_index': ate_index,
                'first_ate': first_ate,
                'reward_ate': reward_ate,
                'omission_index': omission_index,
                'first_omission': first_omission,
                'reward_omission': reward_omission
            }
            licking_dict[day.name] = day_licks_onsets
        np.save(dict_path, licking_dict)


def main():
    """Find the onsets of every mouse of the opto food week."""
    for mouse_dict in MICE:
        if WEEK_TYPE in mouse_dict:
            mouse = Mouse(mouse_dict, mouse_dict[DAYS], mouse_dict[WEEK_TYPE])
            FoodConsumptionOnsets(mouse).run()
            print(f'finished {mouse.name}')


if __name__ == '__main__':
    main()
