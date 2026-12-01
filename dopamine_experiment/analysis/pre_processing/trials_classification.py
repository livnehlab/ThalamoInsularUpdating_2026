import numpy as np
from os import listdir
from os.path import join, exists
from scipy import signal
from sklearn.preprocessing import MinMaxScaler

from core.configurations import *
from core.mouse import Mouse
from core.processor import Processor

MIN_BB_INTERVAL = int(13 * Processor.SEC_HZ)
MAX_BB_INTERVAL = int(16 * Processor.SEC_HZ)
VIDEO_HZ = 15


# ── Special cases (manual QC marker files in each run folder) ─────────────────
# The trial numbers in the file names are indices within the run, so everything below is done per run.

def special_cases(path):
    """Marker names found in the run folder, each followed by its file name(s) when the file name carries
    trial numbers / roi values."""
    special_case = []
    all_files = listdir(path)
    if any('stuck_BB_down' in file_name for file_name in all_files):  # When BB down works with no pellet
        special_case.append('stuck_BB_down')
    if any('ate_fast' in file_name for file_name in all_files):  # When the mouse ate fast so there is no pellet labeling
        special_case.append('ate_fast')
        [special_case.append(file_name) for file_name in all_files if 'ate_fast' in file_name]
    if any('bb_up_problem' in file_name for file_name in all_files):  # When BB up does not work but pellet came
        special_case.append('bb_up_problem')
    if any('bb_up_double' in file_name for file_name in all_files):  # When BB up has 2 peaks but one pellet
        special_case.append('bb_up_double')
        [special_case.append(file_name) for file_name in all_files if 'bb_up_double' in file_name]
    if any('ate_late' in file_name for file_name in all_files):  # When the mouse took the pellet just when the bridge opened
        special_case.append('ate_late')
    if any('problem_ate' in file_name for file_name in all_files):  # When the classification is 'problem' but the mouse ate
        special_case.append('problem_ate')
    if any('increase_problem' in file_name for file_name in all_files):  # No increase but the mouse ate and there is BB_down
        special_case.append('increase_problem')
        [special_case.append(file_name) for file_name in all_files if 'increase_problem' in file_name]
    if any('ignore_roi' in file_name for file_name in all_files):  # Pellet-tracking area to ignore
        special_case.append('ignore_roi')
        [special_case.append(file_name) for file_name in all_files if 'ignore_roi' in file_name]

    return special_case


def find_seperator_and_not_good_trials(special_case_name, current_special_case):
    """Trial numbers written in a marker file name, e.g. ate_fast_133_138 -> [133, 138]."""
    file_name_index = current_special_case.index(special_case_name) + 1
    seperator_indices = [m for m, ltr in enumerate(current_special_case[file_name_index]) if ltr == '_']
    not_good_trials = []
    if special_case_name == 'bb_up_double':
        seperator_to_iter = 2
        final_seperator = 3
    if special_case_name == 'ate_fast' or special_case_name == 'increase_problem':
        seperator_to_iter = 1
        final_seperator = 2
    if len(seperator_indices) > seperator_to_iter:
        for sep in range(len(seperator_indices) - seperator_to_iter):
            if special_case_name == 'bb_up_double':
                index = sep + 2
            elif special_case_name == 'ate_fast' or special_case_name == 'increase_problem':
                index = sep + 1
            if sep == len(seperator_indices) - final_seperator:
                current_trial_ind = [seperator_indices[index] + 1,
                                     len(current_special_case[file_name_index])]
            else:
                current_trial_ind = [seperator_indices[index] + 1, seperator_indices[index + 1] - 1]
            not_good_trials.append(
                int(current_special_case[file_name_index][current_trial_ind[0]:current_trial_ind[1] + 1]))

    return seperator_indices, not_good_trials


# ── DLC pellet-position processing (per run) ──────────────────────────────────

def find_increases_start(peak, data):
    left_bound = 0
    for i in range(peak - 1, -1, -1):
        if data[i] < data[i - 1]:
            left_bound = i
            break
    return left_bound


def find_increases(arr, sec_hz, min_value):
    """Find the frame where the pellet was grabbed: the onset of the first
    real peak in the (min-max normalized) y-trace after the pellet first
    becomes visible. Returns None if the pellet is never visible, or only
    visible too close to the end of the trial to detect a grab."""
    try:
        first_value = np.where(np.array(arr) > 0)[0][0]
        if first_value > len(arr) - sec_hz:
            return None
    except IndexError:
        return None
    scaler = MinMaxScaler()
    arr_without_lows = [min_value if x < min_value else x for x in arr]
    normalized_array = np.concatenate(scaler.fit_transform(np.array(arr_without_lows).reshape(-1, 1)))
    max_value = normalized_array[np.where(normalized_array == max(normalized_array[first_value + 1:]))[0][0]]
    height_value = max(np.mean(normalized_array), 0.5 * max_value)
    increases = []
    peaks_index = signal.find_peaks(normalized_array, height=height_value, prominence=0.2, wlen=int(2 * sec_hz))[0]
    for peak in peaks_index:
        increases.append(find_increases_start(peak, normalized_array))

    if len(increases) == 0:
        return None
    else:
        relevant_increases = np.where(np.array(peaks_index) > first_value + 1)[0]
        if len(relevant_increases) > 0:
            if increases[relevant_increases[0]] == 0:
                if len(relevant_increases) > 1:
                    return increases[relevant_increases[1]]
                else:
                    return None
            else:
                return increases[relevant_increases[0]]
        else:
            return None


def process_pellet_position(y_position, sec_hz, frame_height, x_position, current_special_case):
    """Convert raw pellet y-tracking (per trial) into height-above-bottom
    and detect grab ('increase') frames. See find_increases.
    With an ignore_roi marker (ignore_roi_<min y>_<max y>[_<min x>_<max x>]), tracked points inside
    that area are set to 0."""

    # Find parameters for special case - ignore roi
    if 'ignore_roi' in current_special_case:
        file_name_index = current_special_case.index('ignore_roi') + 1
        seperator_indices = [m for m, ltr in enumerate(current_special_case[file_name_index]) if ltr == '_']
        min_y_ind = [seperator_indices[1] + 1, seperator_indices[2] - 1]
        min_y = float(current_special_case[file_name_index][min_y_ind[0]:min_y_ind[1] + 1])
        if len(seperator_indices) == 5:
            max_y_ind = [seperator_indices[2] + 1, seperator_indices[3] - 1]
            max_y = float(current_special_case[file_name_index][max_y_ind[0]:max_y_ind[1] + 1])
            min_x_ind = [seperator_indices[3] + 1, seperator_indices[4] - 1]
            min_x = float(current_special_case[file_name_index][min_x_ind[0]:min_x_ind[1] + 1])
            max_x_ind = [seperator_indices[4] + 1, len(current_special_case[file_name_index])]
            max_x = float(current_special_case[file_name_index][max_x_ind[0]:max_x_ind[1] + 1])
        else:
            max_y_ind = [seperator_indices[2] + 1, len(current_special_case[file_name_index])]
            max_y = float(current_special_case[file_name_index][max_y_ind[0]:max_y_ind[1] + 1])

    processed_position = []
    for trial in range(len(y_position)):
        current_trial = []
        current_y = y_position[trial]
        for i in range(len(current_y) - 1):
            if current_y[i] == 0.0:
                current_trial.append(0)
            else:
                current_trial.append(frame_height - current_y[i])
            # Treat special case to ignore roi
            if 'ignore_roi' in current_special_case:
                if len(seperator_indices) == 5:
                    if (max_y >= current_trial[i] >= min_y) and (max_x >= x_position[trial][i] >= min_x):
                        current_trial[i] = 0
                else:
                    if max_y >= current_trial[i] >= min_y:
                        current_trial[i] = 0
        processed_position.append(current_trial)

    filter_value = max(np.concatenate(processed_position)) - 100
    filtered_y = [list(filter(lambda x: x > filter_value, trial)) for trial in processed_position]
    min_value = np.median(np.concatenate(filtered_y)) - 50
    increases = [find_increases(trial, sec_hz, min_value) for trial in processed_position]

    return processed_position, increases


def load_and_combine(path, file_name):
    all_data = []
    data_paths = [join(path, file) for file in listdir(path) if file.endswith(file_name)]
    for data_path in data_paths:
        data = np.load(data_path)
        all_data.extend(data)
    return all_data


def find_cues_onsets(cues):
    cues_onsets = []
    for i in range(len(cues) - 1):
        if cues[i] < 70 and 70 < cues[i + 1] < 75:
            cues_onsets.append(i + 1)
    return cues_onsets


def separate_by_trials(cues_onsets, pellet_array):
    pellet_array_by_trials = []
    for i in range(len(cues_onsets) - 1):
        diff = cues_onsets[i] - (2 * VIDEO_HZ)
        if diff < 0:
            current_trial = [pellet_array[0]] * abs(diff) + list(pellet_array[0:cues_onsets[i + 1]])
        else:
            current_trial = pellet_array[cues_onsets[i] - (2 * VIDEO_HZ):cues_onsets[i + 1]]
        pellet_array_by_trials.append(current_trial)
    return pellet_array_by_trials


def change_frequency(data_to_change, final_hz):
    """Upsample each trial from VIDEO_HZ to final_hz (photometry rate)."""
    new_data = []
    if final_hz == 50:
        for i in range(len(data_to_change)):
            current_trial_to_change = data_to_change[i]
            new_trial = []
            round_count = 0
            for ind in range(len(current_trial_to_change)):
                if round_count in [1, 4, 7, 10, 13]:
                    new_trial.extend([current_trial_to_change[ind]] * 4)
                else:
                    new_trial.extend([current_trial_to_change[ind]] * 3)
                round_count += 1
                if round_count == VIDEO_HZ:
                    round_count = 0
            new_data.append(new_trial)

    elif final_hz == 45:
        for i in range(len(data_to_change)):
            current_trial_to_change = data_to_change[i]
            new_trial = []
            for ind in range(len(current_trial_to_change)):
                new_trial.extend([current_trial_to_change[ind]] * 3)
            new_data.append(new_trial)

    return new_data


def process_tongue_frames(tongue_y_array):
    """Binarize tongue-tracking into a per-frame lick signal (DLC-based,
    distinct from the MonkeyLogic sensor-based pellet_licks)."""
    licks_pellet_dlc = []
    for trial in range(len(tongue_y_array)):
        current_licks = [0 if frame == 0 else 1 for frame in tongue_y_array[trial]]
        licks_pellet_dlc.append(current_licks)
    return licks_pellet_dlc


def process_run(run_path, final_hz, current_special_case):
    """Load this run's video + DLC position tracking, and produce
    per-trial processed pellet y-position, grab-frame ('increase'), and
    DLC-based pellet licks, matched to the run's trials via its cue array."""
    cues_array = load_and_combine(run_path, 'cue_array.npy')
    cues_onsets = find_cues_onsets(cues_array)

    # Water-only runs have no video / DLC tracking: no pellet seen, no grab, no DLC licks
    if not exists(join(run_path, 'positions.npy')):
        n_trials = len(cues_onsets) - 1
        return [[0]] * n_trials, [None] * n_trials, [[0]] * n_trials

    frame_height = int(np.load(join(run_path, 'video_height.npy')))  # frame height of the cropped video

    positions = np.load(join(run_path, 'positions.npy'), allow_pickle=True)[()]
    pellet_y_array = positions['y_pellet1']
    pellet_x_array = positions['x_pellet1']
    tongue_y_array = positions['y_tongue']

    pellet_y_by_trials = separate_by_trials(cues_onsets, pellet_y_array)
    pellet_x_by_trials = separate_by_trials(cues_onsets, pellet_x_array)
    tongue_y_by_trials = separate_by_trials(cues_onsets, tongue_y_array)

    pellet_y_by_trials = change_frequency(pellet_y_by_trials, final_hz)
    pellet_x_by_trials = change_frequency(pellet_x_by_trials, final_hz)
    tongue_y_by_trials = change_frequency(tongue_y_by_trials, final_hz)

    processed_pellet_y, increases = process_pellet_position(pellet_y_by_trials, final_hz, frame_height,
                                                            pellet_x_by_trials, current_special_case)
    licks_pellet_dlc = process_tongue_frames(tongue_y_by_trials)

    return processed_pellet_y, increases, licks_pellet_dlc


# ── Trial classification ──────────────────────────────────────────────────────

def trials_classification(cues, licks_fluid, licks_pellet_dlc, original_pellet_y, increases_original, bb_up, bb_down,
                          bb_up_peaks, bb_down_peaks, sec_hz, current_special_case):
    """Classify each trial of one run (drank/not_drank/ate/not_ate/neutral/omission/surprise/problem) from
    the cue type, fluid licks, beam breaks, DLC pellet position and DLC pellet licks, including the run's
    manual special cases. Returns the per-trial classification and the reward timing (frame of first
    lick for water, frame of pellet grab for food; 0 when there is no reward)."""
    if 'ate_fast' in current_special_case:
        seperator_indices_ate_fast, not_good_trials_ate_fast = find_seperator_and_not_good_trials(
            'ate_fast', current_special_case)
    if 'increase_problem' in current_special_case:
        seperator_indices_increase_problem, not_good_trials_increase_problem = find_seperator_and_not_good_trials(
            'increase_problem', current_special_case)
    if 'bb_up_double' in current_special_case:
        seperator_indices_bb_up_double, not_good_trials_bb_up_double = find_seperator_and_not_good_trials(
            'bb_up_double', current_special_case)

    pellet_y = original_pellet_y.copy()
    increases = increases_original.copy()
    bb_up_peaks = list(bb_up_peaks)
    trials_type = []
    food_reward_timing = []
    water_reward_timing = []
    pre_frames = int(sec_hz * Processor.SEC_PRE_TRIAL)

    # threshold for dropped pellet
    filter_value = max(np.concatenate(pellet_y)) - 100

    only_water = len(np.where(np.array(cues) == Processor.PELLET_SIGNAL)[0]) == 0

    for i, cue in enumerate(cues):
        classified = False
        increase = increases[i]
        water_reward_timing.append(0)

        if not only_water:
            # pellet from previous trial still in the cap - problem
            cap_pre_trial = np.where(np.array(pellet_y[i][:pre_frames]) != 0.0)[0]
            if len(cap_pre_trial) > 0:
                trials_type.append(Processor.PROBLEM)
                food_reward_timing.append(0)
                classified = True

        # Neutral/omission trials - nothing was dispensed, so flag PROBLEM if
        # there's unexpected beam-break activity, else classify directly.
        for trial_signal, trial_classify in [
            [Processor.FLUID_OMISS_SIGNAL, Processor.OMISSION_WATER],
            [Processor.PELLET_OMISS_SIGNAL, Processor.OMISSION_PELLET],
            [Processor.NEUTRAL_SIGNAL, Processor.NEUTRAL],
        ]:
            if cue == trial_signal and not classified:
                if 'stuck_BB_down' in current_special_case:
                    bb_down[i] = [0] * len(bb_down[i])
                try:
                    if sum(bb_up[i]) > 0 or sum(bb_down[i]) > 0:
                        trials_type.append(Processor.PROBLEM)
                    else:
                        trials_type.append(trial_classify)
                except IndexError:
                    trials_type.append(trial_classify)
                food_reward_timing.append(0)
                classified = True

        # Water trials (regular + surprise)
        if (cue == Processor.FLUID_SIGNAL or cue == Processor.FLUID_SURPRISE_SIGNAL) and not classified:
            if 'stuck_BB_down' in current_special_case:
                bb_down[i] = [0] * len(bb_down[i])
            if not only_water and (sum(bb_up[i]) > 0 or sum(bb_down[i]) > 0):
                trials_type.append(Processor.PROBLEM)
            else:
                licks_after_cue = np.where(np.array(licks_fluid[i][4 * sec_hz:]) == 1)[0]
                if len(licks_after_cue) > 0:
                    trials_type.append(Processor.DRANK)
                    water_reward_timing[-1] = 4 * sec_hz + licks_after_cue[0]
                else:
                    trials_type.append(Processor.NOT_DRANK)
            food_reward_timing.append(0)

            if cue == Processor.FLUID_SURPRISE_SIGNAL:
                if trials_type[-1] == Processor.DRANK:
                    trials_type[-1] = Processor.SURPRISE_FLUID_DRANK
                elif trials_type[-1] == Processor.NOT_DRANK:
                    trials_type[-1] = Processor.SURPRISE_FLUID_NOT_DRANK

        # Food trials (regular + surprise)
        elif (cue == Processor.PELLET_SIGNAL or cue == Processor.PELLET_SURPRISE_SIGNAL) and not classified:
            bb_up_frames = np.where(np.array(bb_up[i]) == 1)[0]
            bb_down_frames = np.where(np.array(bb_down[i]) == 1)[0]
            pellet_y_array = pellet_y[i]
            pellet_y_frames = np.where(np.array(pellet_y_array) > 0)[0]

            if 'bb_up_double' in current_special_case:
                if i in not_good_trials_bb_up_double:
                    bb_up_peaks[i] = 1

            # No increase detected, but pellet was visible for a while and
            # never fell through the gate - the increase was likely missed
            if not increase and len(pellet_y_frames) > (sec_hz / 10) and bb_down_peaks[i] == 0:
                increase = pellet_y_frames[-1]
            elif 'increase_problem' in current_special_case:
                if i in not_good_trials_increase_problem:
                    increase = pellet_y_frames[-1]

            # Pellet didn't arrive / wasn't recognized
            if bb_up_peaks[i] == 0 or len(pellet_y_frames) == 0:
                if 'ate_fast' in current_special_case and bb_up_peaks[i] != 0:
                    if len(seperator_indices_ate_fast) == 1:
                        trials_type.append(Processor.ATE)
                        food_reward_timing.append(bb_up_frames[-1] + 1)
                    else:
                        if i in not_good_trials_ate_fast:
                            trials_type.append(Processor.PROBLEM)
                            food_reward_timing.append(0)
                        else:
                            trials_type.append(Processor.ATE)
                            food_reward_timing.append(bb_up_frames[-1] + 1)
                elif 'bb_up_problem' in current_special_case and len(pellet_y_frames) != 0:
                    trials_type.append(Processor.ATE)
                    food_reward_timing.append(pellet_y_frames[-1])
                else:
                    trials_type.append(Processor.PROBLEM)
                    food_reward_timing.append(0)

            # Pellet didn't fall until the last 2 sec
            elif pellet_y_frames[-1] > len(pellet_y_array) - 2 * sec_hz:
                trials_type.append(Processor.PROBLEM)
                food_reward_timing.append(0)

            elif bb_up_peaks[i] == 1 and bb_down_peaks[i] == 0:
                if not increase:
                    trials_type.append(Processor.PROBLEM)
                    food_reward_timing.append(0)
                elif bb_up_frames[0] > increase:
                    # Recognition problem, bb_up after increase
                    trials_type.append(Processor.PROBLEM)
                    food_reward_timing.append(0)
                # Took the pellet before the gate
                elif increase < bb_up_frames[0] + MIN_BB_INTERVAL:
                    if pellet_y_array[pellet_y_frames[-1]] < filter_value:
                        # Dropped pellet
                        if len([pellet_y_array[f] for f in pellet_y_frames if pellet_y_array[f] > filter_value]) < 3 \
                                and sum(licks_pellet_dlc[i][pellet_y_frames[0]:pellet_y_frames[-1]]) == 0:
                            # pellet dropped, but recognized increase
                            trials_type.append(Processor.PROBLEM)
                            food_reward_timing.append(0)
                        else:
                            # took the pellet and dropped part of it
                            trials_type.append(Processor.ATE)
                            food_reward_timing.append(increase)
                    else:
                        trials_type.append(Processor.ATE)
                        food_reward_timing.append(increase)
                elif 'ate_late' in current_special_case:
                    trials_type.append(Processor.ATE)
                    food_reward_timing.append(increase)
                else:
                    # Increased after the gate
                    trials_type.append(Processor.PROBLEM)
                    food_reward_timing.append(0)

            elif bb_up_peaks[i] == 1 and bb_down_peaks[i] > 0:
                if bb_up_frames[0] + sec_hz > bb_down_frames[0] > pellet_y_frames[-1]:
                    # pellet fell before the gate, not crumbles
                    trials_type.append(Processor.PROBLEM)
                    food_reward_timing.append(0)
                elif pellet_y_frames[-1] > bb_up_frames[0] + MAX_BB_INTERVAL and increase is None:
                    # Fell normally
                    trials_type.append(Processor.NOT_ATE)
                    food_reward_timing.append(0)
                elif pellet_y_frames[-1] < bb_down_frames[0] - sec_hz and increase is None:
                    # Recognition problem - the pellet disappeared before the bb down, but wasn't taken
                    trials_type.append(Processor.PROBLEM)
                    food_reward_timing.append(0)
                elif increase is None:
                    trials_type.append(Processor.NOT_ATE)
                    food_reward_timing.append(0)
                elif bb_up_frames[0] > increase:
                    # Recognition problem, bb_up after increase
                    trials_type.append(Processor.PROBLEM)
                    food_reward_timing.append(0)
                elif increase < pellet_y_frames[0] + int(sec_hz / 6) and \
                        pellet_y_frames[-1] > bb_up_frames[0] + MIN_BB_INTERVAL:
                    # Problematic recognition, but the pellet was in the cap (gap in the beginning)
                    trials_type.append(Processor.NOT_ATE)
                    food_reward_timing.append(0)
                elif increase > bb_down_frames[0] - sec_hz and \
                        bb_down_frames[0] > bb_up_frames[0] + MIN_BB_INTERVAL:
                    # The increase is just before the bb-down, probably moved with the gate
                    trials_type.append(Processor.NOT_ATE)
                    food_reward_timing.append(0)
                # Supposed to be not ate, but found licks or potential crumbles
                elif sum(licks_pellet_dlc[i][:pellet_y_frames[-1]]) > 0 or \
                        bb_down_frames[0] < bb_up_frames[0] + MIN_BB_INTERVAL:
                    # threshold for ate by previous ate trials of this run
                    if Processor.ATE in trials_type:
                        ate_trials_index = np.where(np.array(trials_type) == Processor.ATE)[0]
                        ate_trials_thresh = []
                        for t in ate_trials_index:
                            # don't take dropped-values for the threshold calculation
                            filtered_t = list(filter(lambda x: x > filter_value, pellet_y[t]))
                            if len(filtered_t) != 0:
                                ate_trials_thresh.append(max(filtered_t) - min(filtered_t))
                        thresh_ate = np.median(ate_trials_thresh) / 2

                        filtered_y = list(filter(lambda x: x > filter_value, pellet_y[i]))
                        if max(filtered_y) - min(filtered_y) > thresh_ate and sum(licks_pellet_dlc[i]) > 0:
                            # Took the pellet and ate it, or part of it (licks or crumbles)
                            trials_type.append(Processor.ATE)
                            food_reward_timing.append(increase)
                        elif 'problem_ate' in current_special_case:
                            trials_type.append(Processor.ATE)
                            food_reward_timing.append(increase)
                        else:
                            trials_type.append(Processor.PROBLEM)
                            food_reward_timing.append(0)
                    elif 'problem_ate' in current_special_case:
                        trials_type.append(Processor.ATE)
                        food_reward_timing.append(increase)
                    else:
                        trials_type.append(Processor.PROBLEM)
                        food_reward_timing.append(0)
                else:
                    # Weird case
                    trials_type.append(Processor.PROBLEM)
                    food_reward_timing.append(0)

            elif bb_up_peaks[i] == 2 and bb_down_peaks[i] == 0:
                if not increase:
                    trials_type.append(Processor.PROBLEM)
                    food_reward_timing.append(0)
                elif bb_up_frames[0] > increase:
                    trials_type.append(Processor.PROBLEM)
                    food_reward_timing.append(0)
                elif increase < bb_up_frames[0] + MAX_BB_INTERVAL and \
                        sum(licks_pellet_dlc[i][pre_frames:pellet_y_frames[-1]]) > 0:
                    trials_type.append(Processor.ATE)
                    food_reward_timing.append(increase)
                else:
                    trials_type.append(Processor.PROBLEM)
                    food_reward_timing.append(0)
            else:
                # 2+ pellets fell, can't determine whether eaten
                trials_type.append(Processor.PROBLEM)
                food_reward_timing.append(0)

            if cue == Processor.PELLET_SURPRISE_SIGNAL:
                if trials_type[-1] == Processor.ATE:
                    trials_type[-1] = Processor.SURPRISE_PELLET_ATE
                elif trials_type[-1] == Processor.NOT_ATE:
                    trials_type[-1] = Processor.SURPRISE_PELLET_NOT_ATE

    assert len(cues) == len(trials_type) == len(food_reward_timing) == len(water_reward_timing)
    return trials_type, food_reward_timing, water_reward_timing


def analyze_day(day):
    """Process each run's DLC tracking, classify the day's trials run by run, and re-save
    behavioral_data.npy with 'classification', 'food_reward_timing', 'water_reward_timing' and
    'licks_pellet_dlc' added."""
    behavior_data = np.load(join(day.path, 'behavioral_data.npy'), allow_pickle=True)[()]
    final_hz = Processor.SEC_HZ

    # DLC processing per run, with each run's own special-case marker files
    runs = []
    for run_path in day.run_paths():
        current_special_case = special_cases(run_path)
        run_pellet_y, run_increases, run_licks_dlc = process_run(run_path, final_hz, current_special_case)
        runs.append((run_path, current_special_case, run_pellet_y, run_increases, run_licks_dlc))

    # Cross-check: DLC-derived trial count (from each run's own video cue
    # signal) should match the MonkeyLogic-derived trial count for the day
    # (from process_behavior_data.py, via the .mat files).
    assert sum(len(run[2]) for run in runs) == len(behavior_data['cues'])

    # Classification per run (marker trial numbers, thresholds and 'only water' are per run).
    # Copies of the beam breaks, so the stuck_BB_down handling doesn't change the saved data.
    bb_up = [list(trial) for trial in behavior_data['bb_up']]
    bb_down = [list(trial) for trial in behavior_data['bb_down']]
    trials_type, food_reward_timing, water_reward_timing = [], [], []
    processed_pellet_y, licks_pellet_dlc = [], []
    start = 0
    for run_path, current_special_case, run_pellet_y, run_increases, run_licks_dlc in runs:
        run_trials = slice(start, start + len(run_pellet_y))
        if not exists(join(run_path, 'positions.npy')) and \
                any(cue in (Processor.PELLET_SIGNAL, Processor.PELLET_SURPRISE_SIGNAL)
                    for cue in behavior_data['cues'][run_trials]):
            raise ValueError(f'{run_path} has food trials but no DLC tracking (positions.npy)')
        run_bb_up, run_bb_down = bb_up[run_trials], bb_down[run_trials]
        bb_up_peaks = [len(signal.find_peaks(trial)[0]) for trial in run_bb_up]
        bb_down_peaks = [len(signal.find_peaks(trial)[0]) for trial in run_bb_down]

        run_type, run_food_timing, run_water_timing = trials_classification(
            behavior_data['cues'][run_trials], behavior_data['water_licks'][run_trials], run_licks_dlc,
            run_pellet_y, run_increases, run_bb_up, run_bb_down, bb_up_peaks, bb_down_peaks, final_hz,
            current_special_case)

        trials_type.extend(run_type)
        food_reward_timing.extend(run_food_timing)
        water_reward_timing.extend(run_water_timing)
        processed_pellet_y.extend(run_pellet_y)
        licks_pellet_dlc.extend(run_licks_dlc)
        start += len(run_pellet_y)

    behavior_data['classification'] = trials_type
    behavior_data['food_reward_timing'] = food_reward_timing
    behavior_data['water_reward_timing'] = water_reward_timing
    behavior_data['licks_pellet_dlc'] = licks_pellet_dlc

    save_path = join(day.path, 'behavioral_data.npy')
    np.save(save_path, behavior_data)
    print(f'finished classifying {day.mouse_name} {day.name}')


def main():
    for m in ALL_MICE:
        mouse = Mouse(m)
        for day in mouse.days:
            analyze_day(day)


if __name__ == '__main__':
    main()