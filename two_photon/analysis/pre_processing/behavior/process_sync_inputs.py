"""Turn the sync recording of every run into the inputs dictionary of its trials.

The ThorSync file holds one analog channel per behavioural signal, sampled far
faster than the microscope frames. Each channel is reduced to one value per
frame, cut into trials at the cue onsets, and saved beside the run as
<run>_inputs_dict.npy. The beam breaks are counted before that reduction, on the
raw signal, where two breaks inside one frame are still two.

First step of the behaviour pipeline: process_pellet_position.py adds the pellet
positions to these dictionaries, and classify_trials.py reads them afterwards.
"""
import h5py
import numpy as np
from scipy import signal
from os import listdir
from os.path import join

from core.config import *
from core.run import Run
from core.mouse import Mouse
from core.experiment_constants import ExperimentConstants
from analysis.pre_processing.behavior.behavior_analyzer import group_by_trials

MICE = ALL_MICE

# The real signal reaches 5 V, so 2 V is a safe threshold for a genuine event
THRESH_VOLTAGE = 2

# A cue is only the start of a new trial when the signal was quiet for this long
# before it. Real trials are at least 14 seconds apart, while a glitch can follow
# a cue by about a second, so anything in between separates the two. Opto days
# carry a light only trial of 100 milliseconds, which any threshold would swallow.
SEC_BETWEEN_CUES = 5
SEC_BETWEEN_CUES_LIGHT = 0

# How long the last trial of a run runs for, having no cue after it to end it
SEC_LAST_TRIAL = 20


class SyncInputs(ExperimentConstants):
    """The inputs dictionary of one run, built from its sync recording."""

    def __init__(self, sec_hz, is_light, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.sec_hz = sec_hz
        self.thresh_voltage = THRESH_VOLTAGE
        self.sec_between_cues = SEC_BETWEEN_CUES_LIGHT if is_light else SEC_BETWEEN_CUES

    @property
    def frames_pre_trial(self):
        return self.sec_hz * self.sec_pre_trial

    @staticmethod
    def find_frames_onset(frames_counter):
        """The raw sample each frame starts at, from the frame counter channel."""
        flat_nums = frames_counter[:].ravel()
        onsets = list(np.flatnonzero(np.diff(flat_nums)) + 1)

        frame_length = onsets[1] - onsets[0]
        onsets.append(onsets[-1] + frame_length)

        return onsets

    @staticmethod
    def find_frames_onset_intervals(frames):
        """The raw sample each frame starts at, for runs holding no frame counter."""
        onsets = []
        for i in range(len(frames) - 1):
            if frames[i + 1] == 1 and frames[i] == 0:
                onsets.append(i + 1)

        frame_length = onsets[1] - onsets[0]
        onsets.append(onsets[-1] + frame_length)

        return onsets

    def down_sample(self, array, onsets, negative_water_voltage, is_water=False):
        """Reduce a raw channel to one value per frame, 1 when the signal was up."""
        if is_water and negative_water_voltage:
            array *= -1
        binary_array = np.round(array)
        new_array = []
        start = onsets[0]
        for i in range(1, len(onsets)):
            new_value = int(max(binary_array[start:onsets[i]])[0])
            if new_value > self.thresh_voltage:
                new_array.append(1)
            else:
                new_array.append(0)
            start = onsets[i]
        return new_array

    def find_inputs(self, path, is_water_ai14, negative_water):
        """Read every behavioural channel of a run, reduced to one value per frame.

        The raw beam break channels are kept as they are, since their peaks have
        to be counted before the reduction.
        """
        sync_dir = [join(path, f) for f in listdir(path) if 'sync' in f][0]
        sync_file = [join(sync_dir, f) for f in listdir(sync_dir) if 'h5' in f][0]
        file = h5py.File(sync_file)

        print('looking for frames onsets')
        try:
            frames = file['CI']['FrameCounter']
            frames_onset = self.find_frames_onset(frames)
        except KeyError:
            frames = np.array(file['DI']['FrameOut'])
            frames_onset = self.find_frames_onset_intervals(frames)

        all_inputs = {
            'frames_array': frames[::100],
            'frames_onset': frames_onset,
            'raw_bb_up': np.concatenate(np.array(file['AI']['ai4'])),
            'raw_bb_down': np.concatenate(np.array(file['AI']['ai2']))}

        if 'aom' in file['AI'].keys():
            water_port = 'aom'
        elif is_water_ai14:
            water_port = 'ai14'
        else:
            water_port = 'ai6'

        try:
            all_inputs['licks_water'] = self.down_sample(
                np.array(file['AI'][water_port]), frames_onset, negative_water, is_water=True)
        except KeyError:
            all_inputs['licks_water'] = []
            print('did not found licks_water')

        for channel, name in [
            ['ai01', 'opto_array'],
            ['ai2', 'bb_down'],
            ['ai3', 'codes'],
            ['ai4', 'bb_up'],
            ['ai5', 'licks_pellet']
        ]:
            try:
                all_inputs[name] = self.down_sample(
                    np.array(file['AI'][channel]), frames_onset, negative_water)
                print(f'working on {channel}')
            except KeyError:
                all_inputs[name] = []
                print(f'did not found {name}')
        return all_inputs

    def count_bb_peaks(self, raw_array, frames_onset, trials_onsets):
        """Count the beam breaks of every trial, on the raw signal.

        They have to be counted before down_sample reduces the channel to one
        value per frame: two breaks falling inside the same frame would be merged
        into one there, and the amplitude needed to tell a real break from noise
        would be gone.

        frames_onset holds the raw sample each frame starts at, which is what
        turns a trial boundary in frames into one in raw samples.
        """
        peaks_per_trial = []
        last_frame = len(frames_onset) - 1
        for i in range(len(trials_onsets) - 1):
            start_frame = max(trials_onsets[i], 0)
            end_frame = min(trials_onsets[i + 1], last_frame)
            trial = raw_array[frames_onset[start_frame]: frames_onset[end_frame]]
            clipped_trial = np.clip(trial, a_min=None, a_max=self.thresh_voltage)
            peaks_per_trial.append(len(signal.find_peaks(clipped_trial, height=self.thresh_voltage)[0]))
        return peaks_per_trial

    def find_trials_onset(self, cues_array, cues, ml_priority=False):
        """The frame each trial starts at, and the cues that go with them.

        A cue only opens a new trial when the signal was quiet for
        sec_between_cues before it, which keeps the glitch that can follow a cue
        from being read as a trial of its own.

        The onsets are then matched against the cues MonkeyLogic recorded, since
        the two systems do not always start and stop together.
        """
        signals_frames = []
        space = 0
        space_between_cues = self.sec_between_cues * self.sec_hz
        for i in range(1, len(cues_array)):
            if cues_array[i - 1] == 0 and cues_array[i] == 1:
                if not signals_frames:
                    signals_frames.append(i)
                    space = 0
                elif space > space_between_cues:
                    signals_frames.append(i)
                    space = 0
            elif cues_array[i] == 0:
                space += 1

        # Only if not opto and too many cues found
        if len(signals_frames) > len(cues):
            if ml_priority:
                signals_frames = signals_frames[:len(cues)]
            else:
                if len(signals_frames) - len(cues) > 2:
                    raise ValueError(
                        f'Monkey logic cues not matching thorsync. '
                        f'ML: {len(cues)}, 2P: {len(signals_frames) - 1}')
                trials_spacing = [signals_frames[i + 1] - signals_frames[i] for i in range(len(signals_frames) - 1)]
                problem_trial = np.where(np.array(trials_spacing) == min(trials_spacing))[0][0]
                del signals_frames[problem_trial]

        last_cue_start = np.where(np.array(cues_array) == 1)[0][-1]
        last_trial_end = min(last_cue_start + self.sec_hz * SEC_LAST_TRIAL, len(cues_array))

        if len(cues) == 0:
            signals_frames.append(last_trial_end)
            return signals_frames, cues

        signals_frames.append(last_trial_end)

        # Not including last trial if it was cut in the middle
        if len(cues_array) < signals_frames[-1]:
            print('*' * 40)
            print('deleting last trial')
            print('*' * 40)
            del signals_frames[-1]
            cues = cues[:-1]

        # If monkey logic started before the 2p, delete first cue
        if cues_array[0] == 1:
            cues = cues[1:]

        # Correcting cues number in case two photon stopped before monkey logic
        minimal_trials_recorded = min(len(cues), len(signals_frames) - 1)

        if len(cues) != len(signals_frames) - 1:
            print('*' * 40)
            print('Monkey logic cues not matching thorsync')
            print(f'ML: {len(cues)}')
            print(f'2P: {len(signals_frames) - 1}')
            print(f'Final trials to analyze: {minimal_trials_recorded}')
            print('*' * 40)

        return signals_frames[:minimal_trials_recorded + 1], cues[:minimal_trials_recorded]

    def create_trials_dict(self, path, cues, is_water_ai14, negative_water):
        """Build the inputs dictionary of one run, every channel cut into trials."""
        inputs = self.find_inputs(path, is_water_ai14, negative_water)

        original_trials_onsets, final_cues = self.find_trials_onset(inputs['codes'], cues)
        trials_onsets = [i - self.frames_pre_trial for i in original_trials_onsets]

        all_data = {
            'licks_water': group_by_trials(inputs['licks_water'], trials_onsets),
            'licks_pellet': group_by_trials(inputs['licks_pellet'], trials_onsets),
            'cues': final_cues,
            'cues_trials': group_by_trials(inputs['codes'], trials_onsets),
            'frames': inputs['frames_array'],
            'bb_up': group_by_trials(inputs['bb_up'], trials_onsets),
            'bb_down': group_by_trials(inputs['bb_down'], trials_onsets),
            'bb_up_peaks': self.count_bb_peaks(inputs['raw_bb_up'], inputs['frames_onset'], trials_onsets),
            'bb_down_peaks': self.count_bb_peaks(inputs['raw_bb_down'], inputs['frames_onset'], trials_onsets),
            'opto_signal': group_by_trials(inputs['opto_array'], trials_onsets),
            'classification_signals': {
                'drank': self.drank, 'not_drank': self.not_drank, 'ate': self.ate, 'not_ate': self.not_ate,
                'neutral': self.neutral, 'omission_water': self.omission_water, 'omission_food': self.omission_pellet,
                'problem': self.problem},
            'original_trials_onsets': original_trials_onsets,
            'trials_onsets': trials_onsets
        }

        return all_data

    @staticmethod
    def fix_double_inputs(run_paths):
        """Halve the inputs of a day recorded at double the frame rate.

        Every pair of frames becomes one, so that the dictionaries match the
        activity, which suite2p already averaged the same way.
        """
        dict_paths = [[join(path, file) for file in listdir(path)
                       if 'inputs_dict' in file][0] for path in run_paths]

        for path in dict_paths:
            data = np.load(path, allow_pickle=True)[()]
            new_data = data.copy()
            for key in [
                'licks_water', 'licks_pellet', 'cues_trials', 'bb_up', 'bb_down', 'opto_signal'
            ]:
                try:
                    original_trials = data[key]
                    new_trials = []
                    for trial in original_trials:
                        new_trials.append(np.maximum.reduceat(trial, range(0, len(trial), 2)))

                    new_data[key] = new_trials
                except KeyError:
                    pass

            for key in ['original_trials_onsets', 'trials_onsets']:
                old_onsets = data[key]
                new_onsets = [round(o / 2) for o in old_onsets]
                new_data[key] = new_onsets

            np.save(path, new_data)


def process_runs_inputs(day):
    """Save the inputs dictionary of every run of the day."""
    for run_path in day.runs_paths:
        run = Run(run_path, day.sec_hz, day.is_water_ai14, day.negative_water_voltage)
        sync_inputs = SyncInputs(day.sec_hz, day.is_light)
        data = sync_inputs.create_trials_dict(
            run.path, run.cues, run.diff_water, run.negative_water_voltage)
        np.save(join(run.path, f'{run.name}_inputs_dict.npy'), data)
        print(f'saved inputs dict for {run.name}')

    if day.is_double:
        SyncInputs.fix_double_inputs(day.runs_paths)


def main():
    for mouse_dict in MICE:
        experiments_days = [mouse_dict[key] for key in mouse_dict.keys() if 'days' in key]
        for days in experiments_days:
            mouse = Mouse(mouse_dict, days)
            for day in mouse.days:
                process_runs_inputs(day)


if __name__ == '__main__':
    main()
