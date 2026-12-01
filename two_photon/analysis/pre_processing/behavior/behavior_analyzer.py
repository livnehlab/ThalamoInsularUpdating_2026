"""The helpers shared by more than one step of the behaviour pipeline."""
import numpy as np
from scipy import signal
from sklearn.preprocessing import MinMaxScaler

# DeepLabCut reports how sure it is of every point, and the unsure ones are dropped
LIKELIHOOD_THRESH = 0.95


def group_by_trials(array, signals_frames):
    """Cut an array into trials.

    Every trial starts frames_pre_trial before its cue, so the first one can
    reach back before the recording began. The frames that are missing are
    filled with None rather than dropped, to keep every trial the same length.
    """
    trials = []
    if len(array):
        for i in range(len(signals_frames) - 1):
            start = signals_frames[i]
            end = signals_frames[i + 1]
            if start < 0:
                trials.append([None] * -start + list(array[0: end]))
            else:
                trials.append(array[start: end])
    return trials


def find_x_y_coordinates(df, name):
    """The x and y of one tracked point, with the unsure frames set to zero."""
    all_relevant_columns = [c for c in df.columns if name in c]

    x_column = [c for c in all_relevant_columns if f'{name}_x' in c][0]
    y_column = [c for c in all_relevant_columns if f'{name}_y' in c][0]
    likelihood_column = [c for c in all_relevant_columns if f'{name}_likelihood' in c][0]

    x_values = df[x_column]
    y_values = df[y_column]
    likelihood_values = df[likelihood_column]

    x_values_filtered = np.where(likelihood_values > LIKELIHOOD_THRESH, x_values, 0)
    y_values_filtered = np.where(likelihood_values > LIKELIHOOD_THRESH, y_values, 0)
    return x_values_filtered, y_values_filtered

def find_increases_start(peak, data):
    """Walk back from a peak to the frame where it started rising."""
    left_bound = 0
    for i in range(peak - 1, 0, -1):
        if data[i] < data[i - 1]:
            left_bound = i
            break
    return left_bound


def find_increases(arr, sec_hz, min_value):
    """The frame the mouse took the food in, or None when it did not.

    The array is flattened below min_value and scaled to itself, so that trials
    can be compared whatever their range. The first peak that stands out from
    the trial is taken as the moment of taking, and the returned frame is where
    the rise towards it began rather than the peak itself.
    """
    try:
        first_value = np.where(np.array(arr) > 0)[0][0]
        if first_value > len(arr) - sec_hz:
            return None
    except IndexError:
        return None
    scaler = MinMaxScaler()
    arr_without_lows = [min_value if x < min_value else x for x in arr]
    normalized_array = np.concatenate(scaler.fit_transform(np.array(arr_without_lows).reshape(-1, 1)))
    max_value = normalized_array[np.where(normalized_array == max(normalized_array[first_value + 2:]))[0][0]]
    height_value = max(np.mean(normalized_array), 0.5 * max_value)
    increases = []
    peaks_index = signal.find_peaks(normalized_array, height=height_value, prominence=0.2, wlen=int(2 * sec_hz))[0]
    for peak in peaks_index:
        increases.append(find_increases_start(peak, normalized_array))

    if len(increases) == 0:
        return None

    relevant_increases = np.where(np.array(peaks_index) > first_value + 1)[0]
    if len(relevant_increases) == 0:
        return None

    if increases[relevant_increases[0]] == 0:
        if len(relevant_increases) > 1:
            return max(increases[relevant_increases[1]], first_value)
        return None

    return max(increases[relevant_increases[0]], first_value)
