"""Add the pellet position of every trial to the inputs dictionaries of a day.

DeepLabCut tracks the pellet in the behaviour video, and its output is sampled by
video frame rather than by microscope frame. Here it is matched to the length of
the run, cut into trials, measured from the floor upwards, and saved back into
the dictionary as pellet_x, pellet_y, and the frame the mouse took the pellet in.

Second step of the behaviour pipeline: runs on the dictionaries written by
process_sync_inputs.py, and classify_trials.py uses the increases saved here.
"""
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from os.path import join, dirname
from multiprocessing import Pool

from core.config import *
from core.mouse import Mouse
from analysis.pre_processing.behavior.behavior_analyzer import group_by_trials, find_increases, find_x_y_coordinates

MICE = [MOUSE3]
DAYS = ['20220614']

# The pellet only counts as raised when it is within this distance of the highest
# point it reached in the run, and the height it is measured against is the median
# of those raised frames, less a margin
PELLET_RAISED_MARGIN = 100
PELLET_HEIGHT_MARGIN = 50


def load_first_frame(video_path):
    """The first frame of a video, used for its size and as a background for the figure."""
    cap = cv2.VideoCapture(video_path)
    _, first_frame = cap.read()
    cap.release()
    return first_frame


def interpolate_short_arrays(array, final_length):
    """Stretch an array to final_length, holding each value until the next one."""
    old_timebase = np.arange(len(array))
    new_timebase = np.linspace(0, len(array) - 1, num=final_length + 1)
    new_data = np.zeros_like(new_timebase)

    # Copy the original data to the corresponding positions in new_data
    old_idx = np.round(old_timebase * (len(new_timebase) - 1) / (len(old_timebase) - 1)).astype(int)
    new_data[old_idx] = array

    for i in range(len(new_data)):
        if i not in old_idx:
            new_data[i] = new_data[i - 1]

    return new_data


def find_relevant_indexes(array, index, start, finish):
    """The mean of the video frames falling inside one microscope frame."""
    relevant_indexes = []
    for i in index:
        if start <= i[1] < finish:
            relevant_indexes.append(i[0])
        if i[1] > finish:
            break
    new_pellet_array = array[relevant_indexes[0]: relevant_indexes[-1] + 1]
    return new_pellet_array.mean()


def down_sample_array(array, final_length, pool):
    """Shrink an array to final_length by averaging the frames that fall together."""
    correct_index = list(zip(np.arange(len(array)), np.linspace(0, final_length, len(array))))
    down_sampled_array = pool.starmap(
        find_relevant_indexes, [(array, correct_index, i, i + 1) for i in range(final_length)])
    return np.array(down_sampled_array)


def calculate_positions(data_path, frame, length_run):
    """The tracked positions of one run, matched to the number of frames it holds.

    The video and the microscope run at different rates, so the tracking is
    either stretched or averaged down to the length of the run. A figure of every
    tracked point over the first frame is saved beside the data, to check the
    tracking by eye.
    """
    path_image = join(dirname(data_path), 'pellets_coordinates.jpg')
    data_df = pd.read_hdf(data_path)
    data_df.columns = ['_'.join(col).strip() for col in data_df.columns.values]

    x_pellet, y_pellet = find_x_y_coordinates(data_df, 'pellet')
    x_pupil, y_pupil = find_x_y_coordinates(data_df, 'pupil')

    plt.scatter(x_pellet, y_pellet, color='red', marker='o')
    plt.scatter(x_pupil, y_pupil, color='purple', marker='o')
    plt.imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    plt.savefig(path_image)
    plt.close()

    # Both branches end on exactly length_run frames: interpolate_short_arrays
    # returns one value more than it is asked for, down_sample_array returns
    # exactly as many.
    if len(x_pellet) < length_run:
        x_pellet = interpolate_short_arrays(x_pellet, length_run - 1)
        y_pellet = interpolate_short_arrays(y_pellet, length_run - 1)

    elif len(x_pellet) > length_run:
        with Pool() as pool:
            x_pellet = down_sample_array(x_pellet, length_run, pool)
            y_pellet = down_sample_array(y_pellet, length_run, pool)

    return {'x_pellet': x_pellet, 'y_pellet': y_pellet}


def process_pellet_position(y_position, sec_hz, frame_height):
    """Measure the pellet from the floor up, and find when the mouse took it.

    DeepLabCut counts y downwards from the top of the frame, so the values are
    turned around to read as a height. Frames where the pellet was not seen stay
    at zero.
    """
    processed_position = []
    for current_y in y_position:
        current_trial = [0 if y == 0.0 else frame_height - y for y in current_y]
        processed_position.append(current_trial)

    filter_value = max(np.concatenate(processed_position)) - PELLET_RAISED_MARGIN
    filtered_y = [list(filter(lambda x: x > filter_value, trial)) for trial in processed_position]
    min_value = np.median(np.concatenate(filtered_y)) - PELLET_HEIGHT_MARGIN
    increase = [find_increases(trial, sec_hz, min_value) for trial in processed_position]

    return processed_position, increase


def analyze_day(day):
    """Add the pellet positions of every run of the day to its inputs dictionary."""
    frames_per_run = day.find_frames_per_run()
    runs_length = [frames_per_run[i + 1] - frames_per_run[i] for i in range(len(frames_per_run) - 1)]

    for i, run_path in enumerate(day.runs_paths):
        behavior_dict_path = day.find_in_dir(run_path, 'inputs_dict')
        behavioral_dict = np.load(behavior_dict_path, allow_pickle=True)[()]
        length_run = runs_length[i]
        trials_onsets = behavioral_dict['trials_onsets']

        data_path = day.find_in_dir(run_path, 'h5')
        video_path = day.find_in_dir(run_path, 'cropped.mp4')

        frame = load_first_frame(video_path)
        positions_dict = calculate_positions(data_path, frame, length_run)

        pellet_y_array = group_by_trials(positions_dict['y_pellet'], trials_onsets)
        pellet_x_trials = group_by_trials(positions_dict['x_pellet'], trials_onsets)
        processed_y, increases = process_pellet_position(pellet_y_array, day.sec_hz, frame.shape[0])

        behavioral_dict['pellet_y'] = processed_y
        behavioral_dict['pellet_x'] = pellet_x_trials
        behavioral_dict['increases'] = increases
        np.save(behavior_dict_path, behavioral_dict)
        print(f'Finished {run_path}')

    print(f'finished analyzing {day.mouse_name} {day.name}')


def main():
    for mouse_dict in MICE:
        mouse = Mouse(mouse_dict, DAYS)
        for day in mouse.days:
            analyze_day(day)


if __name__ == '__main__':
    main()
