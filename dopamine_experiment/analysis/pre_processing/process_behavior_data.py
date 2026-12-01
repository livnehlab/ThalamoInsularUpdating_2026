import scipy.io
import numpy as np
from os import listdir
from os.path import join

from core.configurations import *
from core.mouse import Mouse
from core.processor import Processor

MLSH = 1000
final_hz = Processor.SEC_HZ
START_CUE_CODE = 23


def combine_all_behavior(data_dicts):
    cues = []
    water_licks = []
    pellet_licks = []
    bb_up = []
    bb_down = []
    for d in data_dicts:
        cues.extend([int(i) for i in d['cues']])
        water_licks.extend(d['licks_fluid'])
        pellet_licks.extend(d['licks_pellet'])
        bb_up.extend(d['bb_up'])
        bb_down.extend(d['bb_down'])
    all_behavior = {
        'cues': cues,
        'water_licks': water_licks,
        'pellet_licks': pellet_licks,
        'bb_up': bb_up,
        'bb_down': bb_down
    }
    return all_behavior


def cues_time(data, n_cues):
    """ Finding the cue timing in the trial """
    cues_timing = []
    for trial in range(1, n_cues + 1):
        behavioral_codes = data[f'Trial{trial}']['BehavioralCodes'][0][0][0][0][1]
        codes_timing = data[f'Trial{trial}']['BehavioralCodes'][0][0][0][0][0]
        if START_CUE_CODE not in behavioral_codes:
            start_cue = np.where(behavioral_codes == 27)[0]
        else:
            start_cue = np.where(behavioral_codes == START_CUE_CODE)[0]
        cues_timing.append(codes_timing[start_cue][0][0])
    return cues_timing


def calculate_licks(mat_data, data_type, cues_timing):
    """ Rearrange licks by correct trials (start with cue, finish before next cue)
        Down sampling to photometry hz
        """
    licks = [mat_data[f'Trial{i}'][0][0][10][0][0][11][0][0][data_type] for i in range(1, len(cues_timing) + 1)]
    first_trial = [0] * 2 * MLSH + list(licks[0][int(cues_timing[0]):]) + list(
        licks[1][:int(cues_timing[1])][:- 2 * MLSH])
    licks_array = [first_trial]
    for i in range(1, len(licks) - 1):
        timing = cues_timing[i]
        cue_array = licks[i][int(timing) - 2 * MLSH:]
        iti_array = licks[i + 1][:int(cues_timing[i + 1])][:- 2 * MLSH]
        licks_array.append(list(cue_array) + list(iti_array))
    reshaped_trials = reduce_hz(licks_array)

    return reshaped_trials


def reduce_hz(plot):
    """ Receiving MonkeyLogic array.
        Down sampling to photometry HZ """
    final_array = []
    reduced_size = int(MLSH / final_hz)
    for trial in plot:
        reduced_array = []
        for i in range(0, len(trial), reduced_size):
            reduced_data = trial[i: i + reduced_size]
            if sum(reduced_data) > 0:
                reduced_array.append(1)
            else:
                reduced_array.append(0)
        final_array.append(reduced_array)
    return final_array


def processed_mat_file(path):
    """ Loading MonkeyLogic file.
        Returning cues type and down sampled pellet/fluid licks and beam
        breaks by trial. No classification here - that's done by a
        separate preprocessing step (trials_classification.py) that also
        incorporates DLC-based pellet tracking, and re-saves this file's
        output with a 'classification' field added.
        """
    mat_path = [join(path, p) for p in listdir(path) if 'mat' in p][0]
    mat_data = scipy.io.loadmat(mat_path)
    # remove the last cue- the inputs recording stops after it
    cues = mat_data['TrialRecord'][0][0][7][0][:-1]
    cues_timing = cues_time(mat_data, len(cues) + 1)
    licks_fluid = calculate_licks(mat_data, 0, cues_timing)
    licks_pellet = calculate_licks(mat_data, 1, cues_timing)
    bb_up = calculate_licks(mat_data, 2, cues_timing)
    bb_down = calculate_licks(mat_data, 3, cues_timing)

    b_dict = {
        'cues': cues,
        'licks_fluid': licks_fluid,
        'licks_pellet': licks_pellet,
        'bb_up': bb_up,
        'bb_down': bb_down
    }

    return b_dict


def analyze_day(day):
    processed_behavior = [processed_mat_file(run_path) for run_path in day.run_paths()]
    all_behavior_dict = combine_all_behavior(processed_behavior)

    save_path = join(day.path, 'behavioral_data.npy')
    np.save(save_path, all_behavior_dict)
    print(f'finished analyzing {day.mouse_name} {day.name}')


def main():
    for m in ALL_MICE:
        mouse = Mouse(m)
        for day in mouse.days:
            analyze_day(day)


if __name__ == '__main__':
    main()
    