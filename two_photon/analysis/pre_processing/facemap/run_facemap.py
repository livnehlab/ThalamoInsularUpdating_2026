"""Run facemap over the behaviour videos of a day and keep its output beside them.

Every video is first cropped to the region picked in select_video_rois.py, then
handed to facemap, which decomposes the motion inside the chosen ROI into its
components and writes them into a proc file. The videos are processed several at
a time, so the ROIs of all of them are picked first and the processing itself
runs without anyone watching.

facemap reads each video many times over, so the work is done against a copy on
the local disk and the results are moved back beside the original afterwards.
"""
import shutil
import numpy as np
from os import remove
from facemap import process
from multiprocessing import Pool
from os.path import dirname, basename, join

from core.config import *
from core.mouse import Mouse
from analysis.pre_processing.facemap.select_video_rois import find_coordinates, crop_video

# The folder on the local disk the videos are processed in
LOCAL_PATH = r'...local_path\processing'

MICE = ALL_MICE
DAYS = 'opto_water_days'

# facemap bins the frame down by this factor before decomposing its motion
SBIN = 4

# How many videos are processed at the same time
N_PROCESSES = 5

# Drawn around each ROI, so that several of them can be told apart in facemap
ROI_COLORS = [[255, 0, 0], [0, 255, 0], [0, 0, 255], [255, 255, 0], [255, 0, 255], [0, 255, 255]]


def create_roi_dict(x_start, x_end, y_start, y_end, roi_idx, video_idx=0, sbin=SBIN):
    """Describe one ROI the way facemap expects to be given it."""
    return {
        'rind': 1,
        'rtype': 'motion SVD',
        'ivid': video_idx,
        'iROI': roi_idx,
        'xrange': np.arange(x_start, x_end),
        'yrange': np.arange(y_start, y_end),
        'xrange_bin': np.arange(x_start // sbin, x_end // sbin),
        'yrange_bin': np.arange(y_start // sbin, y_end // sbin),
        'ymin': y_start,
        'xmin': x_start,
        'saturation': 0.0,
        'brightness': 0.0,
        'color': ROI_COLORS[roi_idx % len(ROI_COLORS)],
        'ellipse': []  # Empty for motion SVD ROIs (used for pupil tracking)
    }


def process_video_with_rois(video_path, rois_coords, sbin=SBIN, savepath=None, motSVD=True, movSVD=False):
    """Decompose the motion inside the ROIs of one video, and return the path of the output."""
    rois = [
        create_roi_dict(x_start, x_end, y_start, y_end, roi_idx=i, sbin=sbin)
        for i, (x_start, x_end, y_start, y_end) in enumerate(rois_coords)
    ]

    proc = {
        'rois': rois,
        'sy': np.array([]),
        'sx': np.array([]),
        'sbin': sbin,
        'fullSVD': False,
        'save_mat': False,
        'savepath': savepath if savepath is not None else dirname(video_path)
    }

    print(f'Processing video with {len(rois)} ROIs...')
    return process.run(
        filenames=[[video_path]],
        sbin=sbin,
        motSVD=motSVD,
        movSVD=movSVD,
        proc=proc,
        savepath=savepath
    )


def copy_and_crop(video_path, crop_coords):
    """Copy a video to the local disk and write its cropped version beside the copy."""
    local_path = join(LOCAL_PATH, basename(video_path))
    shutil.copyfile(video_path, local_path)

    cropped_video_path = join(LOCAL_PATH, f'{basename(video_path)[:-4]}_facemap.mp4')
    crop_video(local_path, cropped_video_path, crop_coords)

    return local_path, cropped_video_path


def rewrite_output_paths(results_path, cropped_video_path, base_path):
    """Point the paths facemap wrote into its output at where the files end up.

    facemap records the folder it ran in, which is the local disk, and both the
    output and the cropped video are moved beside the original video afterwards.
    The version of facemap decides which of the three keys it used, so all three
    are rewritten.
    """
    proc_output = np.load(results_path, allow_pickle=True)[()]

    if 'filenames' in proc_output:
        proc_output['filenames'] = [[join(base_path, basename(cropped_video_path))]]

    if 'save_path' in proc_output:
        proc_output['save_path'] = join(base_path, basename(results_path))

    if 'savepath' in proc_output:
        proc_output['savepath'] = base_path

    np.save(results_path, proc_output)


def move_results_to_data(results_path, cropped_video_path, local_path, base_path):
    """Move the output and the cropped video beside the original, and drop the local copy."""
    results_in_data = join(base_path, basename(results_path))
    shutil.move(results_path, results_in_data)
    shutil.move(cropped_video_path, join(base_path, basename(cropped_video_path)))
    remove(local_path)

    return results_in_data


def process_single_video(data):
    """Crop one video, decompose its motion, and leave the output beside the original."""
    video_path, crop_coords, rois_coords = data
    print(f'Processing video {basename(video_path)}')
    base_path = dirname(video_path)

    local_path, cropped_video_path = copy_and_crop(video_path, crop_coords)
    results_path = process_video_with_rois(cropped_video_path, rois_coords)
    rewrite_output_paths(results_path, cropped_video_path, base_path)
    results_in_data = move_results_to_data(results_path, cropped_video_path, local_path, base_path)

    print(f'Finished video {basename(video_path)}')
    return results_in_data


def main():
    data_to_run = []
    for mouse_dict in MICE:
        if DAYS not in mouse_dict.keys():
            continue

        mouse = Mouse(mouse_dict, mouse_dict[DAYS])
        # Days ending with 'b' are a separate second session recorded on the same date; skipped here
        relevant_days = [day for day in mouse.days if day.name[-1] != 'b']

        for day in relevant_days:
            for run_path in day.runs_paths:
                print(f'Choosing ROIs {mouse.name} {day.name} run {run_path[-1]}')
                video_path = join(run_path, f'{mouse.name}_{day.name}_run{run_path[-1]}.mp4')
                crop_coords, rois_coords = find_coordinates(video_path)
                data_to_run.append([video_path, crop_coords, rois_coords])

    with Pool(N_PROCESSES) as pool:
        pool.map(process_single_video, data_to_run)


if __name__ == '__main__':
    main()
