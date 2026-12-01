import numpy as np
from os.path import join
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler

from core.configurations import *
from core.mouse import Mouse
from analysis.preprocessing.create_day_data import save_day_data

DAYS = 'food_days'

def find_peaks(trials):
    """Count 0->1 rising edges per trial in a binary signal (e.g. how many
    times a beam break fired during that trial)."""
    peaks = []
    for trial in trials:
        peaks.append(len([i for i in range(1, len(trial)) if trial[i] == 1 and trial[i - 1] == 0]))
    return peaks


def classify_day(day):
    """Classify every trial in a day as DRANK/NOT_DRANK/ATE/NOT_ATE/NEUTRAL/PROBLEM/DROPPED_PELLET.

    Sensors used for food trials:
    - bb_up: IR beam break that fires when a pellet is dispensed (sent).
    - bb_down: IR beam break that fires when a pellet falls through the gate
      uneaten, after the gate times out (~15s).
    - pellet_y: tracked vertical position of the pellet (from video), used to
      tell whether/when a pellet is visibly present, and find increases.
    - increases (per trial, from data_dict['increases'], same length as cues, calculated from "pellet y"):
      the frame at which the pellet was grabbed with the tongue, i.e. actually
      taken by the mouse. 0/None/falsy means no grab was detected in that trial.
    - licks_pellet (licks_food): touch sensor around the food cap; used to
      confirm the mouse was interacting with the pellet even without a
      detected 'increase'.

    Water trials are classified simply: DRANK if any water lick occurs after
    the cue+pre window, else NOT_DRANK.

    Food trials go through a decision tree based on how many times bb_up/
    bb_down fired (bb_up_peaks/bb_down_peaks) and the pellet_y/increase/licks
    signals, to distinguish a clean ATE / NOT_ATE from ambiguous sensor
    readings (PROBLEM) or a pellet that was grabbed but then dropped
    (DROPPED_PELLET). Trials with pellet residue detected right at the start
    (before this trial's cue) are marked PROBLEM, and the previous trial is
    retroactively marked PROBLEM too, since that residue likely came from it.

    Saves 'trials_type' into the day's JSON data and returns the updated dict.
    """
    pre_frames = FRAME_RATE * 2
    cue_frames = FRAME_RATE * 2
    max_bb_interval = FRAME_RATE * 16
    min_bb_interval = FRAME_RATE * 13

    data_dict = day.day_data()
    cues, licks_water, licks_pellet, bb_up, bb_down = [data_dict[key] for key in [
        'cues', 'licks_water', 'licks_food', 'bb_up', 'bb_down']]
    try:
        pellet_y = data_dict['pellet_y'].copy()
        increases = data_dict['increases'].copy()
    except KeyError:
        pellet_y = [np.zeros(10) for _ in range(len(cues))]
        increases = [0] * len(cues)
    bb_up_peaks = find_peaks(bb_up)
    bb_down_peaks = find_peaks(bb_down)
    filter_value = max(np.concatenate(pellet_y)) - 150

    only_water = False
    index_food = np.where(np.array(cues) == FOOD_SIGNAL)[0]

    if len(index_food) == 0:
        only_water = True

    trials_classification = []
    for i, cue in enumerate(cues):
        classified = False
        increase = increases[i]

        if not only_water:
            cap_pre_trial = np.where(np.array(pellet_y[i][:pre_frames]) != 0.0)[0]
            if len(cap_pre_trial) > 3:
                trials_classification.append(PROBLEM)
                if i > 0:
                    trials_classification[-2] = PROBLEM  # leftover pellet from the previous trial
                classified = True

        if cue == NEUTRAL_SIGNAL and not classified:
            trials_classification.append(NEUTRAL)

        # water trials
        elif cue == WATER_SIGNAL and not classified:
            if sum(licks_water[i][pre_frames + cue_frames:]) > 0:
                trials_classification.append(DRANK)
            else:
                trials_classification.append(NOT_DRANK)

        # food trials
        elif cue == FOOD_SIGNAL and not classified:
            bb_up_frames = np.where(np.array(bb_up[i]) == 1)[0]
            bb_down_frames = np.where(np.array(bb_down[i]) == 1)[0]
            pellet_y_array = pellet_y[i]
            pellet_y_frames = np.where(np.array(pellet_y_array) > 0)[0]
            if not increase and bb_down_peaks[i] == 0 and len(pellet_y_frames) > 0:
                increase = pellet_y_frames[-1]

            if bb_up_peaks[i] == 0:
                # Pellet dispense was never detected - sensor/dispensing failure
                trials_classification.append(PROBLEM)

            elif len(pellet_y_frames) == 0:
                # Pellet was dispensed but never visually detected; fall back
                # on comparing how many times it was sent vs. fell uneaten
                if bb_up_peaks[i] > bb_down_peaks[i]:
                    trials_classification.append(ATE)
                else:
                    trials_classification.append(NOT_ATE)

            # If the pellet didn't fall until the last 2 sec
            elif pellet_y_frames[-1] > len(pellet_y_array) - 2 * FRAME_RATE:
                trials_classification.append(PROBLEM)

            elif bb_up_peaks[i] == 1 and bb_down_peaks[i] == 0:
                # Pellet dispensed once and never fell through the gate uneaten
                # No increase-fell
                if not increase:
                    # Problem with the low beam break
                    if pellet_y_frames[-1] < bb_up_frames[0] + max_bb_interval \
                            and sum(licks_pellet[i][:pellet_y_frames[-1]]) == 0 \
                            and len(pellet_y_frames) > FRAME_RATE * 2:
                        trials_classification.append(NOT_ATE)
                    else:
                        trials_classification.append(PROBLEM)
                elif bb_up_frames[0] > increase:
                    # Some recognition problem
                    trials_classification.append(PROBLEM)
                # Took the pellet before the gate
                elif increase < bb_up_frames[0] + min_bb_interval:
                    if pellet_y_array[pellet_y_frames[-1]] < filter_value:
                        # Dropped pellet, if was licked will take care later
                        if len([pellet_y_array[f] for f in pellet_y_frames if pellet_y_array[f] > filter_value]
                               ) < 3 and sum(licks_pellet[i][pellet_y_frames[0]:pellet_y_frames[-1]]) == 0:
                            # pellet dropped, but recognized increase
                            trials_classification.append(PROBLEM)
                        else:
                            trials_classification.append(DROPPED_PELLET)
                    else:
                        trials_classification.append(ATE)
                else:
                    trials_classification.append(PROBLEM)

            elif bb_up_peaks[i] == 1 and bb_down_peaks[i] > 0:
                # Pellet dispensed once and fell through the gate uneaten at
                # least once - may have been grabbed and then dropped
                if bb_up_frames[0] + FRAME_RATE > bb_down_frames[0] > pellet_y_frames[-1]:
                    # pellet fell before the gate, not crumbles
                    trials_classification.append(PROBLEM)
                elif pellet_y_frames[-1] > bb_up_frames[0] + max_bb_interval and increase is None:
                    # Fell normally and I pushed it
                    trials_classification.append(PROBLEM)
                elif pellet_y_frames[-1] < bb_down_frames[0] - FRAME_RATE and increase is None:
                    # Recognition problem- the pellet disappeared before the bb down, but wasn't taken
                    trials_classification.append(PROBLEM)
                elif increase is None:
                    trials_classification.append(NOT_ATE)
                else:
                    if bb_up_frames[0] > increase:
                        # Recognition problem
                        trials_classification.append(PROBLEM)
                    elif increase < pellet_y_frames[0] + int(FRAME_RATE / 6) and \
                            pellet_y_frames[-1] > bb_up_frames[0] + min_bb_interval:
                        # Problematic recognition, but the pellet was in the cap (gap in the beginning)
                        trials_classification.append(NOT_ATE)
                    elif increase > bb_down_frames[0] - FRAME_RATE and \
                            bb_down_frames[0] > bb_up_frames[0] + min_bb_interval:
                        # The increase is just before the bb-down, probably moved with the gate
                        trials_classification.append(NOT_ATE)
                    else:
                        # Weird case
                        trials_classification.append(PROBLEM)

            elif bb_up_peaks[i] == 2 and bb_down_peaks[i] < 2:
                # Pellet dispensed twice (e.g. a redispense after a missed
                # first attempt), and didn't fall through uneaten both times
                if not increase:
                    trials_classification.append(PROBLEM)
                elif bb_up_frames[0] > increase:
                    trials_classification.append(PROBLEM)
                elif increase < bb_up_frames[0] + max_bb_interval and \
                        sum(licks_pellet[i][pre_frames:pellet_y_frames[-1]]) > 0:
                    trials_classification.append(ATE)
                else:
                    # other options are problematic
                    trials_classification.append(PROBLEM)
            else:
                # 2 pellets fell, can't determine whether ate or not
                trials_classification.append(PROBLEM)

    assert len(cues) == len(trials_classification)
    data_dict['trials_type'] = trials_classification
    save_day_data(day.day_data_path(), data_dict)
    return data_dict


def create_trials_type_figs(data_dict, trial_type, name, save_path):
    """Plot all raw input signals concatenated across every trial of a given
    trials_type (e.g. all 'ATE' trials), for visual QC of the classification."""
    index = np.where(np.array(data_dict['trials_type']) == trial_type)[0]

    if len(index) > 0:
        plt.figure(figsize=[30, 9])
        plt.suptitle(f'Inputs {name}')
        for trial_input, color in [
            ['licks_food', 'green'],
            ['bb_up', 'yellow'],
            ['bb_down', 'red'],
            ['cues_array', 'gray'],
            ['pellet_y', 'purple'],
            ['licks_water', 'lightblue']
        ]:
            try:
                if trial_input == 'pellet_y':
                    scaler = MinMaxScaler()
                    pellet_array = np.hstack([data_dict[trial_input][i] for i in index])
                    pellet_y = scaler.fit_transform(np.array(pellet_array).reshape(-1, 1))
                    plt.plot(pellet_y, label=trial_input, color=color)
                else:
                    plt.plot(np.hstack([data_dict[trial_input][i] for i in index]), label=trial_input, color=color)
            except (IndexError, KeyError):
                pass
        plt.legend()
        # plt.show()
        plt.savefig(save_path)
        plt.close()


def visualize_trials_types(data_dict, day):
    """Save one QC figure per trials_type for this day (see create_trials_type_figs)."""
    for trial_type, name in [
            [DRANK, 'drank'], [NOT_DRANK, 'not_drank'],
            [ATE, 'ate'], [NOT_ATE, 'not_ate'],
            [NEUTRAL, 'neutral'], [PROBLEM, 'problem'], [DROPPED_PELLET, 'dropped_pellet']]:
        save_path = join(day.path, 'figures', f'{name}_trials.jpg')
        create_trials_type_figs(data_dict, trial_type, name, save_path)


def main():
    for mouse_dict in ALL_MICE:
        if DAYS not in mouse_dict.keys():
            continue
        mouse = Mouse(mouse_dict, mouse_dict[DAYS])
        for day in mouse.days:
            data_dict = classify_day(day)
            visualize_trials_types(data_dict, day)


if '__main__' == __name__:
    main()