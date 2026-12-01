"""Behavioural onsets of the needs week.

Sits in consumption_dicts/. For every day of the week, finds the trials in which
the mouse drank or ate, and the frame at which it did so, and saves them per
week as rewards_indexes_onsets.npy for the analysis scripts to read.
"""
import numpy as np
from os.path import join

from core.config import *
from core.mouse import Mouse
from core.main_analyzer import MainAnalyzer

MICE = ALL_MICE
WEEK_TYPE = 'needs_week'
DAYS = 'needs_days'

# Seconds from the start of a trial to the delivery of the reward: the baseline
# kept before the cue, plus the cue itself.
SEC_TO_REWARD = 4

# Seconds at the end of a trial left out when looking for licks.
SEC_IGNORED_AT_END = 2

DAYS_NAMES = ['day_1', 'day_2', 'day_3', 'day_4', 'day_4b']


class ConsumptionOnsets:
    """The trials of one mouse in which it consumed, and when it did so."""

    def __init__(self, mouse):
        self.mouse = mouse
        self.week_data_dir = mouse.week.data_dir_path
        self.days = self.mouse.days
        self.sec_hz = mouse.sec_hz
        self.main_analyzer = MainAnalyzer(self.sec_hz)

    def load_day_indexes(self, day):
        """The consumed and omitted trials of one day, with their onsets.

        A day holds food trials, water trials or both, so the lists belonging to
        a reward the day did not carry come back empty. Food onsets come from the
        pellet increase, water onsets from the first lick after the reward.
        """
        data = day.load_data_dict()
        trials_type = data['trials_classification']
        index_drank, onsets_drank, index_omission_fluid, onset_omission_fluid, index_ate, onsets_ate, \
            index_ate_full, onsets_ate_full, index_omission_pellet, \
            onset_omission_pellet = [], [], [], [], [], [], [], [], [], []

        is_food = np.where(data['cues'] == day.pellet_signal)[0]
        is_water = np.where(data['cues'] == day.fluid_signal)[0]
        reward_frame = self.sec_hz * SEC_TO_REWARD

        if len(is_food):
            licks_food = data['pellet_licks']
            # The increases were already saved per run during preprocessing and sit
            # in data['increases']. load_increase reads them from there and checks
            # the runs for the no_increases flag. Anything earlier than the reward
            # is dropped, and a flagged run has its increases rebuilt from the last
            # frame the pellet was seen. The classification comes back with them.
            increases, trials_type = self.main_analyzer.load_increase(day, data)
            index_ate = [i for i in np.where(trials_type == day.ate)[0] if increases[i] is not None]
            index_ate_full = [i for i in np.where(
                (trials_type == day.ate) | (trials_type == day.omission_food_taste))[0]
                if increases[i] is not None]
            onsets_ate = [increases[i] for i in index_ate]
            onsets_ate_full = [increases[i] for i in index_ate_full]

            index_omission_pellet = [
                i for i in np.where(trials_type == day.omission_pellet)[0]
                if i < index_ate_full[-1]
                or sum(licks_food[i][reward_frame: -self.sec_hz * SEC_IGNORED_AT_END]) > 0]
            for i in index_omission_pellet:
                licks_trial = [lick for lick in np.where(np.array(licks_food[i]) > 0)[0] if lick > reward_frame]
                if len(licks_trial) == 0:
                    onset_omission_pellet.append(reward_frame)
                else:
                    onset_omission_pellet.append(licks_trial[0])

        if len(is_water):
            licks_water = data['water_licks']
            index_drank = [i for i in np.where(trials_type == day.drank)[0] if
                           sum(licks_water[i][reward_frame:]) > 0]
            onsets_drank = [
                [lick for lick in np.where(np.array(licks_water[i]) > 0)[0] if lick > reward_frame][0]
                for i in index_drank]
            index_omission_fluid = [i for i in np.where(trials_type == day.omission_water)[0] if
                                    sum(licks_water[i][reward_frame:]) > 0]
            onset_omission_fluid = [
                [lick for lick in np.where(np.array(licks_water[i]) > 0)[0] if lick > reward_frame][0]
                for i in index_omission_fluid]

        return index_drank, onsets_drank, index_omission_fluid, onset_omission_fluid, index_ate, onsets_ate, \
            index_ate_full, onsets_ate_full, index_omission_pellet, onset_omission_pellet

    def run(self):
        """Collect every day of the week and save them as one dictionary."""
        dict_days = {}
        for day in range(len(DAYS_NAMES)):
            index_drank, onsets_drank, index_omission_fluid, onset_omission_fluid, index_ate, onsets_ate, \
                index_ate_full, onsets_ate_full, index_omission_pellet, onset_omission_pellet = self.load_day_indexes(
                    self.days[day])
            dict_days[DAYS_NAMES[day]] = {
                'index_drank': index_drank, 'onsets_drank': onsets_drank, 'index_omission_fluid': index_omission_fluid,
                'onsets_omission_fluid': onset_omission_fluid, 'index_ate': index_ate, 'onsets_ate': onsets_ate,
                'index_ate_full': index_ate_full, 'onsets_ate_full': onsets_ate_full,
                'index_omission_pellet': index_omission_pellet, 'onsets_omission_pellet': onset_omission_pellet}
        np.save(join(self.week_data_dir, 'rewards_indexes_onsets.npy'), dict_days)

        print(f'finished {self.mouse.name}')


def main():
    """Find the onsets of every mouse that took part in the needs week."""
    for mouse_dict in MICE:
        if WEEK_TYPE in mouse_dict:
            mouse = Mouse(mouse_dict, mouse_dict[DAYS], mouse_dict[WEEK_TYPE])
            ConsumptionOnsets(mouse).run()


if __name__ == '__main__':
    main()
