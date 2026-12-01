import json
import numpy as np
from scipy import io
from os import listdir
from os.path import join

from core.configurations import *
from core.mouse import Mouse

ORIGINAL_HZ = 100
INPUTS_NAMES = ['cues_array', 'licks_water', 'licks_food', 'bb_up', 'bb_down', 'led']


def downsample_binary(arr):
    """Downsample a binary signal from ORIGINAL_HZ to FRAME_RATE using max-pooling
    (so a 1 anywhere in a bin is preserved, since these are event/onset signals)."""
    factor = int(ORIGINAL_HZ / FRAME_RATE)
    n = len(arr) // factor * factor
    arr = arr[:n]
    return arr.reshape(-1, factor).max(axis=1)


def find_cues(day):
    """Extract per-run cue sequences from the raw MonkeyLogic .mat files for a day.

    Each run folder's .mat file normally stores trial cue identities under
    TrialRecord (data['TrialRecord'][0][0][7][0]). Some older/differently
    -structured files don't have that field, so as a fallback we read the
    cue for each trial individually from its own 'TrialN' struct instead.
    The last entry of each run's cue list is dropped (cues[:-1]) because it
    corresponds to a trial that was cut off before it could be recorded.

    Returns a list (one entry per run) of per-trial cue arrays.
    """
    cues = []
    for run_path in day.run_paths():
        mat_path = [join(run_path, p) for p in listdir(run_path) if p.endswith('mat')][0]
        data = io.loadmat(mat_path)
        try:
            run_cues = data['TrialRecord'][0][0][7][0]
        except KeyError:
            run_cues = [data[f'Trial{i}'][0][0][4][0][0] for i in range(1, len(data.keys()) - 5)]
        cues.append(run_cues[:-1])
    return cues


def save_day_data(path, day_data):
    json_safe = {}
    for key, val in day_data.items():
        if isinstance(val, list) and val and isinstance(val[0], np.ndarray):
            json_safe[key] = [a.tolist() for a in val]
        elif isinstance(val, np.ndarray):
            json_safe[key] = val.tolist()
        else:
            json_safe[key] = val
    with open(path, 'w') as f:
        json.dump(json_safe, f)


def create_day_data(day, ml_cues):
    """Build one day's trial-aligned data from raw per-run recordings and save it as JSON.

    For each run: loads the raw signals (cue, licks, beam breaks, LED) from
    exp_data.npy, downsamples them to FRAME_RATE, and detects cue onsets
    (0->1 transitions in the downsampled cue signal). If the number of
    detected onsets doesn't match the number of cues logged by MonkeyLogic
    (ml_cues), both are truncated to the shorter length to keep them aligned.

    Each onset is shifted back by 2s (FRAME_RATE * 2) so that trial windows
    start 2s before cue onset, then every signal is split into per-trial
    segments at these adjusted onsets (np.split), dropping the first/last
    partial segments.

    Saves the result to '{mouse}_{day}_day_data.json' in the day's folder
    and also returns it (this is the file loaded later by Day.day_data()).
    """
    day_path = day.path
    inputs = ['Cue', 'Lick water', 'Lick food', 'BB up', 'BB down', 'Led']
    run_folders = day.run_paths()

    day_data = {
        'cues_array': [],
        'licks_water': [],
        'licks_food': [],
        'bb_up': [],
        'bb_down': [],
        'led': []
    }
    all_cues = []
    trials_onsets = []
    for i_run, run in enumerate(run_folders):
        data_dict = np.load(join(run, 'exp_data.npy'), allow_pickle=True)[()]

        cues_array = downsample_binary(data_dict['Cue'])
        cues_timing = [i + 1 for i in range(len(cues_array) - 1) if cues_array[i] == 0 and cues_array[i + 1] == 1]
        if len(cues_timing) - 1 != len(ml_cues[i_run]):
            smaller_n = min(len(ml_cues[i_run]), len(cues_timing) - 1)
            cues_timing = cues_timing[:smaller_n + 1]
            ml_cues[i_run] = ml_cues[i_run][:smaller_n]
        all_cues.extend(ml_cues[i_run])

        adjusted_timing = [c - (FRAME_RATE * 2) for c in cues_timing]
        trials_onsets.append(adjusted_timing)

        for i, input_type in enumerate(inputs):
            input_data = data_dict[input_type]
            if input_type == 'Led':
                input_data = 1 - input_data  # LED channel is recorded active-low: 1 = LED on
            if input_type in ['Lick water', 'Lick food']:
                input_data[input_data > 1] = 1  # raw lick signal isn't strictly binary; clip to 0/1
            input_data_reduced = downsample_binary(input_data)

            trials = np.split(input_data_reduced, adjusted_timing)[1:-1]
            day_data[INPUTS_NAMES[i]].extend(trials)
    day_data['cues'] = np.array(all_cues)
    day_data['trials_onsets'] = trials_onsets

    save_day_data(join(day_path, f'{day.mouse_name}_{day.name}_day_data.json'), day_data)
    return day_data


def analyse_day(day):
    cues = find_cues(day)
    create_day_data(day, cues)


def main():
    for days in ['water_days', 'food_days']:
        for mouse_dict in ALL_MICE:
            if days in mouse_dict.keys():
                mouse = Mouse(mouse_dict, mouse_dict[days])
                for day in mouse.days:
                    analyse_day(day)
                print(f'Finished {mouse.name} {days}')


if '__main__' == __name__:
    main()
