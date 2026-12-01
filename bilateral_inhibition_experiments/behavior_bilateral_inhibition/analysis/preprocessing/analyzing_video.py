import cv2
import numpy as np
import pandas as pd
from os import listdir
from scipy import signal
from os.path import join
from sklearn.preprocessing import MinMaxScaler

from core.configurations import *
from core.mouse import Mouse
from analysis.preprocessing.create_day_data import save_day_data

DAYS = 'food_days'


def group_by_trials(array, trials_onsets):
    return np.split(array, trials_onsets)[1:-1]


def get_cropped_video_height(cropped_video_path):
    cap = cv2.VideoCapture(cropped_video_path)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return height


def find_pellet_y(df):
    all_relevant_columns = [c for c in df.columns if 'pellet' in c]

    y_column = [c for c in all_relevant_columns if 'pellet_y' in c][0]
    likelihood_column = [c for c in all_relevant_columns if 'pellet_likelihood' in c][0]

    y_values = df[y_column]
    likelihood_values = df[likelihood_column]

    # Zero out y where tracking likelihood is too low to trust
    y_values_filtered = np.where(likelihood_values > 0.95, y_values, 0)
    return y_values_filtered


def calculate_positions(path_data):
    data_df = pd.read_hdf(path_data)
    data_df.columns = ['_'.join(col).strip() for col in data_df.columns.values]
    return find_pellet_y(data_df)


def find_increases_start(peak, data):
    left_bound = 0
    for i in range(peak - 1, -1, -1):
        if data[i] < data[i - 1]:
            left_bound = i
            break
    return left_bound


def find_increases(arr, min_value):
    """Detect the frame at which the mouse grabbed the pellet with its tongue.

    A grab shows up as a brief upward peak in the pellet's tracked
    height-above-bottom trace. This normalizes the trace, finds such peaks
    (scipy.signal.find_peaks), then for each peak walks backward
    (find_increases_start) to the frame where that rise actually began,
    since the peak itself is slightly after the grab onset.

    Bails out (returns None) if the pellet is never tracked, or is only
    tracked too close to the end of the trial to detect a grab. Among
    peaks after the pellet first becomes visible, returns the onset frame
    of the first one (with a fallback to the next peak if the first onset
    lands exactly at frame 0, which likely means the true onset was cut off).
    """
    try:
        first_value = np.where(np.array(arr) > 0)[0][0]
        if first_value > len(arr) - FRAME_RATE:
            return None
    except IndexError:
        return None
    scaler = MinMaxScaler()
    arr_without_lows = [min_value if x < min_value else x for x in arr]
    normalized_array = np.concatenate(scaler.fit_transform(np.array(arr_without_lows).reshape(-1, 1)))
    max_value = normalized_array[np.where(normalized_array == max(normalized_array[first_value + 2:]))[0][0]]
    height_value = max(np.mean(normalized_array), 0.5 * max_value)
    increases = []
    peaks_index = signal.find_peaks(normalized_array, height=height_value, prominence=0.2, wlen=int(2 * FRAME_RATE))[0]
    for peak in peaks_index:
        increases.append(find_increases_start(peak, normalized_array))

    if len(increases) == 0:
        return None
    else:
        relevant_increases = np.where(np.array(peaks_index) > first_value + 1)[0]
        if len(relevant_increases) > 0:
            if increases[relevant_increases[0]] == 0:
                if len(relevant_increases) > 1:
                    return max(increases[relevant_increases[1]], first_value)
                else:
                    return None
            else:
                return max(increases[relevant_increases[0]], first_value)
        else:
            return None


def process_pellet_position(y_position, frame_height):
    """Convert raw pellet y-tracking (per trial) into height-above-bottom and
    detect grab ('increase') frames.

    Image y increases downward, so frame_height - y flips this into "height
    above the bottom of the frame" (0 = not tracked, larger = higher up),
    which is more intuitive: the pellet starts high (in the dispenser) and
    drops as it falls.

    filter_value isolates near-top values (close to the dispenser/resting
    height) across all trials; min_value is derived from those and used as a
    noise floor for peak-detection in find_increases.

    Returns (processed_position, increase): the height-above-bottom trace
    per trial, and the detected grab-onset frame per trial (or None).
    """
    processed_position = []
    for trial in range(len(y_position)):
        current_trial = []
        current_y = y_position[trial]
        for i in range(len(current_y) - 1):
            if current_y[i] == 0.0:
                current_trial.append(0)
            else:
                current_trial.append(frame_height - current_y[i])
        processed_position.append(current_trial)

    filter_value = max(np.concatenate(processed_position)) - 100
    filtered_y = [list(filter(lambda x: x > filter_value, trial)) for trial in processed_position]
    min_value = np.median(np.concatenate(filtered_y)) - 50
    increase = [find_increases(trial, min_value) for trial in processed_position]

    return processed_position, increase


def analyze(day_data, run, i_run):
    all_files = listdir(run)
    path_video = [join(run, f) for f in all_files if f.endswith('cropped.mp4')][0]
    path_data = [join(run, f) for f in all_files if f.endswith('h5')][0]

    frame_height = get_cropped_video_height(path_video)
    y_pellet = calculate_positions(path_data)
    pellet_y_array = group_by_trials(y_pellet, day_data['trials_onsets'][i_run])
    processed_y, increases = process_pellet_position(pellet_y_array, frame_height)
    return increases, processed_y


def main():
    for mouse_dict in ALL_MICE:
        if DAYS not in mouse_dict.keys():
            continue
        mouse = Mouse(mouse_dict, mouse_dict[DAYS])
        for day in mouse.days:
            day_data = day.day_data()
            day_data_path = day.day_data_path()
            all_increases = []
            all_pellet_y = []
            for i_run, run in enumerate(day.run_paths()):
                increases, pellet_y = analyze(day_data, run, i_run)
                all_increases.extend(increases)
                all_pellet_y.extend(pellet_y)

            day_data['increases'] = all_increases
            day_data['pellet_y'] = all_pellet_y
            save_day_data(day_data_path, day_data)
            print(f'finished {mouse.name} {day.name}')


if __name__ == '__main__':
    main()