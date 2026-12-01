"""Water licking onsets of the cell types week.

Sits in consumption_dicts/. Works on the water day alone, finding for every kind
of water trial the first lick, the lick at which the reward was taken and the
frame the licking bout ended, and saves them per week as licks_onsets.npy.
"""
import numpy as np
from os.path import join

from core.config import *
from core.mouse import Mouse
from core.experiment_constants import ExperimentConstants

MICE = CELL_TYPES_MICE
WEEK_TYPE = 'cell_types_week'
DAYS = 'cell_types_days'

# The water day of the week, the only day this script works on.
WATER_DAY = 0

# Seconds from the start of a trial to the delivery of the reward: the baseline
# kept before the cue, plus the cue itself.
SEC_TO_REWARD = 4

# Seconds from the start of a trial to the onset of the cue, the baseline kept
# before it.
SEC_TO_CUE = 2

# Seconds at the end of a trial left out when looking for licks.
SEC_IGNORED_AT_END = 4

# Seconds after the reward over which the licking rate is measured.
SEC_LICK_RATE_WINDOW = 1

# Trials the licking rate is taken from, before the mouse is sated and slows
# down.
N_TRIALS_LICK_RATE = 50

# A lick rate this many standard deviations below the mean still counts as
# licking. The lower multiplier is used when the higher one falls below zero.
STD_MULTIPLIER = 3
STD_MULTIPLIER_FALLBACK = 2


class CellTypesWaterOnsets(ExperimentConstants):
    """The licking onsets of one mouse, taken from the water day of its week."""

    def __init__(self, mouse, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.mouse = mouse
        self.week = mouse.week
        self.sec_hz = mouse.sec_hz

    def process_licks(self, index, licks, bouts_gap=None):
        """The first lick, the reward lick and the end of the bout, per trial.

        Trials with no licks from the reward up to the last
        SEC_IGNORED_AT_END seconds are left out. The licks come from the saved
        recording, downsampled to its 15 Hz, so a run of consecutive lick frames
        is counted once when measuring the licking rate. Two separate licks
        falling in the same frame cannot be told apart at that rate. The bout
        ends at the first gap between licks longer than bouts_gap, which is
        worked out from the rate of the first trials and then reused for the
        omission and surprise trials, where the mouse licks less.
        """
        relevant_index = [
            i for i in index
            if sum(licks[i][self.sec_hz * SEC_TO_REWARD: -SEC_IGNORED_AT_END * self.sec_hz]) > 0]
        individual_licks = []
        full_licks = []
        for i in relevant_index:
            trial_licks = np.where(np.array(licks[i]) == 1)[0]
            full_licks.append(trial_licks)
            individual_licks.append([trial_licks[n] for n in range(len(trial_licks))
                                     if (n == 0 or trial_licks[n] != trial_licks[n - 1] + 1)])

        if bouts_gap is None:
            first_trials_lick_rate = [
                len([lick for lick in trial
                     if self.sec_hz * SEC_TO_REWARD < lick
                     < self.sec_hz * (SEC_TO_REWARD + SEC_LICK_RATE_WINDOW)])
                for trial in individual_licks[:N_TRIALS_LICK_RATE]]
            thresh_lick_rate = np.mean(first_trials_lick_rate) - STD_MULTIPLIER * np.std(first_trials_lick_rate)
            if thresh_lick_rate < 0:
                thresh_lick_rate = np.mean(first_trials_lick_rate) - \
                                   STD_MULTIPLIER_FALLBACK * np.std(first_trials_lick_rate)
            bouts_gap = int(self.sec_hz / thresh_lick_rate)

        first_lick = []
        reward_onset = []
        licks_offset = []
        for trial_i in range(len(relevant_index)):
            all_licks_trial = full_licks[trial_i]
            first_lick.append([lick for lick in all_licks_trial if lick > self.sec_hz * SEC_TO_CUE][0])
            reward_frame = [lick for lick in all_licks_trial if lick > self.sec_hz * SEC_TO_REWARD][0]
            reward_onset.append(reward_frame)
            last_lick = [
                all_licks_trial[i] for i in range(len(all_licks_trial) - 1)
                if all_licks_trial[i] > reward_frame and all_licks_trial[i + 1] - all_licks_trial[i] > bouts_gap]
            if len(last_lick) == 0:
                last_lick = all_licks_trial[-1]
            else:
                last_lick = last_lick[0]
            licks_offset.append(last_lick)

        return relevant_index, first_lick, reward_onset, licks_offset, bouts_gap

    def run(self):
        """Collect every kind of water trial of the day and save them together."""
        water_day = self.mouse.days[WATER_DAY]
        dict_path = join(self.week.data_dir_path, 'licks_onsets.npy')
        day_data = water_day.load_data_dict()
        trials_classification = day_data['trials_classification']
        drank_trials = np.where(trials_classification == water_day.drank)[0]
        omission_water_trials = np.where(trials_classification == water_day.omission_water)[0]
        surprise_water_trials = np.where(trials_classification == water_day.surprise_fluid)[0]
        licks = day_data['water_licks']

        drank_index, first_drank, reward_drank, offset_drank, bouts_gap = self.process_licks(drank_trials, licks)
        omission_index, first_omission, reward_omission, offset_omission, _ = self.process_licks(
            omission_water_trials, licks, bouts_gap)
        surprise_index, first_surprise, reward_surprise, offset_surprise, _ = self.process_licks(
            surprise_water_trials, licks, bouts_gap)

        dict_licks_onsets = {
            'drank_index': drank_index,
            'first_drank': first_drank,
            'reward_drank': reward_drank,
            'offset_drank': offset_drank,
            'omission_index': omission_index,
            'first_omission': first_omission,
            'reward_omission': reward_omission,
            'offset_omission': offset_omission,
            'surprise_index': surprise_index,
            'first_surprise': first_surprise,
            'reward_surprise': reward_surprise,
            'offset_surprise': offset_surprise,
            'bouts_gap': bouts_gap
        }
        np.save(dict_path, dict_licks_onsets)


def main():
    """Find the licking onsets of every mouse of the cell types week."""
    for mouse_dict in MICE:
        if WEEK_TYPE in mouse_dict:
            mouse = Mouse(mouse_dict, mouse_dict[DAYS], mouse_dict[WEEK_TYPE])
            CellTypesWaterOnsets(mouse).run()
            print(f'finished {mouse.name}')


if __name__ == '__main__':
    main()
