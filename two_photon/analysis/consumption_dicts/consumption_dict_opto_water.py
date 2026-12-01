"""Water licking onsets of the opto water week.

Sits in consumption_dicts/. For every drank and omission trial of every day,
finds the first lick, the lick at which the reward was taken, and the frame the
licking bout ended, and saves them per week as water_licks_onsets.npy.
"""
import h5py
import numpy as np
from os import listdir
from os.path import join, isfile

from core.config import *
from core.mouse import Mouse
from core.experiment_constants import ExperimentConstants
from core.main_analyzer import MainAnalyzer
from analysis.pre_processing.behavior.process_sync_inputs import SyncInputs, THRESH_VOLTAGE
from analysis.pre_processing.behavior.behavior_analyzer import group_by_trials

MICE = OPTO_MICE
WEEK_TYPE = 'opto_water_week'
DAYS = 'opto_water_days'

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


class WaterLicksOnsets(ExperimentConstants):
    """The licking onsets of one mouse, for every day of its week."""

    def __init__(self, mouse, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.mouse = mouse
        self.days = mouse.days
        self.week = mouse.week
        self.sec_hz = mouse.sec_hz
        self.main_analyzer = MainAnalyzer(self.sec_hz)

    def down_sample_water(self, array, onsets, negative_water_voltage):
        """The water channel of one run, reduced to one lick or no lick per frame.

        A lick is the rise of the signal, so a sample only counts when the sample
        before it was low, and the raw samples between two frame onsets collapse
        into that single frame.
        """
        if negative_water_voltage:
            array *= -1
        binary_array = np.round(array)
        binary_array[binary_array >= THRESH_VOLTAGE] = 1
        ones = binary_array == 1
        mask = np.zeros_like(binary_array, dtype=bool)
        mask[0] = ones[0]
        for i in range(1, len(binary_array)):
            mask[i] = ones[i] and not ones[i - 1]

        single_ones = np.where(mask, 1, 0)

        new_array = []
        start = onsets[0]
        for i in range(1, len(onsets)):
            new_value = int(max(single_ones[start:onsets[i]])[0])
            if new_value == 1:
                new_array.append(1)
            else:
                new_array.append(0)
            start = onsets[i]
        return new_array

    def find_individual_licks(self, day):
        """Every lick of every trial of one day, read from the sync recordings.

        The licks are taken from the raw sync channel rather than from the saved
        recording, which was downsampled to its 15 Hz and is slow enough that two
        separate licks can fall in one frame and read as one. They are saved next
        to the day the first time they are worked out, and read back from there
        afterwards.
        """
        trials_per_run = day.load_data_dict()['trials_per_run']
        location = join(day.data_dir_path, 'individual_water_licks.npy')
        if isfile(location):
            return np.load(location, allow_pickle=True)[()]['trials']

        sync_inputs = SyncInputs(day.sec_hz, day.is_light)
        all_water_trials = []
        diff_water = day.is_water_ai14
        negative_water = day.negative_water_voltage
        for i_run, run_path in enumerate(day.runs_paths):
            behavior_dict_path = [join(run_path, p) for p in listdir(run_path) if 'inputs_dict' in p][0]
            cues_type = np.load(behavior_dict_path, allow_pickle=True)[()]['cues']

            sync_dir = [join(run_path, f) for f in listdir(run_path) if 'sync' in f][0]
            sync_file = [join(sync_dir, f) for f in listdir(sync_dir) if 'h5' in f][0]
            file = h5py.File(sync_file)

            try:
                frames = file['CI']['FrameCounter']
                frames_onset = sync_inputs.find_frames_onset(frames)
            except KeyError:
                frames = np.array(file['DI']['FrameOut'])
                frames_onset = sync_inputs.find_frames_onset_intervals(frames)

            cues_array = sync_inputs.down_sample(np.array(file['AI']['ai3']), frames_onset, negative_water)

            if diff_water:
                water_port = 'ai14'
            else:
                water_port = 'ai6'
            water_licks = self.down_sample_water(np.array(file['AI'][water_port]), frames_onset, negative_water)

            original_trials_onsets, final_cues = sync_inputs.find_trials_onset(
                cues_array, cues_type, ml_priority=True)
            trials_onsets = [i - sync_inputs.frames_pre_trial for i in original_trials_onsets]
            water_licks_trials = group_by_trials(water_licks, trials_onsets)
            if len(water_licks_trials) > trials_per_run[i_run]:
                raise ValueError(
                    f'{self.mouse.name} {day.name}: grouped {len(water_licks_trials)} trials '
                    f'out of {trials_per_run[i_run]} in run {i_run}')
            all_water_trials.extend(water_licks_trials[:trials_per_run[i_run]])
        np.save(location, {'trials': all_water_trials})
        return all_water_trials

    def process_licks(self, index, licks, bouts_gap=None):
        """The first lick, the reward lick and the end of the bout, per trial.

        Trials with no licks from the reward up to the last
        SEC_IGNORED_AT_END seconds are left out. The bout ends at the first
        gap between licks longer than bouts_gap, which is worked out from the
        licking rate of the first trials and then reused for the omission trials,
        where the mouse licks less.
        """
        relevant_index = [
            i for i in index
            if sum(licks[i][self.sec_hz * SEC_TO_REWARD: -SEC_IGNORED_AT_END * self.sec_hz]) > 0]
        individual_licks = [np.where(np.array(licks[i]) == 1)[0] for i in relevant_index]

        if bouts_gap is None:
            first_trials_lick_rate = [
                len([i for i in trial
                     if self.sec_hz * SEC_TO_REWARD < i < self.sec_hz * (SEC_TO_REWARD + SEC_LICK_RATE_WINDOW)])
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
            all_licks_trial = individual_licks[trial_i]
            first_lick.append([i for i in all_licks_trial if i >= self.sec_hz * SEC_TO_CUE][0])
            reward_frame = [i for i in all_licks_trial if i >= self.sec_hz * SEC_TO_REWARD][0]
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
        """Collect every day of the week and save them as one dictionary."""
        dict_path = join(self.week.data_dir_path, 'water_licks_onsets.npy')
        licking_dict = {}
        for day in self.days:
            day_data = day.load_data_dict()
            trials_classification = self.main_analyzer.change_to_regular_opto_trials(
                day, day_data['trials_classification'])
            drank_trials = np.where(trials_classification == day.drank)[0]
            omission_water_trials = np.where(trials_classification == day.omission_water)[0]
            licks = self.find_individual_licks(day)

            drank_index, first_drank, reward_drank, offset_drank, bouts_gap = self.process_licks(drank_trials, licks)
            omission_index, first_omission, reward_omission, offset_omission, _ = self.process_licks(
                omission_water_trials, licks, bouts_gap)

            licking_dict[day.name] = {
                'drank_index': drank_index,
                'first_drank': first_drank,
                'reward_drank': reward_drank,
                'offset_drank': offset_drank,
                'omission_index': omission_index,
                'first_omission': first_omission,
                'reward_omission': reward_omission,
                'offset_omission': offset_omission,
                'bouts_gap': bouts_gap
            }
        np.save(dict_path, licking_dict)


def main():
    """Find the licking onsets of every mouse of the opto water week."""
    for mouse_dict in MICE:
        if WEEK_TYPE in mouse_dict:
            mouse = Mouse(mouse_dict, mouse_dict[DAYS], mouse_dict[WEEK_TYPE])
            WaterLicksOnsets(mouse).run()
            print(f'finished {mouse.name}')


if __name__ == '__main__':
    main()
