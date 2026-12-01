"""Combine the two halves of a day into one dictionary.

The cell activity comes from cells/, normalized run by run, and the behaviour
from behavior/, one inputs dictionary per run. Here both are cut into the same
trials and saved together as the day's combined data file, which is what the
analysis scripts read.

Last step of the preprocessing, and the only one that touches both halves.
"""
import numpy as np
from os import listdir
from os.path import join, isdir

from core.config import *
from core.mouse import Mouse

EXPERIMENTS = ['opto_water_days', 'opto_food_days']
FILE_TYPE = 'sw_dff'


def combine_all_runs_inputs(data_dicts, trials_per_run):
    """Concatenate the behaviour of every run of the day, trial by trial.

    Only the trials the activity was cut into are kept, since a run can hold
    behaviour for trials the recording did not reach.

    pellet_y, opto_signal and increases are only present on the days that have
    them, so a day without them ends up with those lists empty.
    """
    combined = {
        'cues': [],
        'trials_classification': [],
        'water_licks': [],
        'pellet_licks': [],
        'pellet_y': [],
        'opto_array': [],
        'increases': []}

    for i, run_data in enumerate(data_dicts):
        n_trials = trials_per_run[i]
        combined['cues'].extend(np.array(run_data['cues'][:n_trials]))
        combined['trials_classification'].extend(np.array(run_data['trials_classification'][:n_trials]))
        combined['water_licks'].extend(run_data['licks_water'][:n_trials])
        combined['pellet_licks'].extend(run_data['licks_pellet'][:n_trials])
        for run_key, combined_key in [
            ['pellet_y', 'pellet_y'], ['opto_signal', 'opto_array'], ['increases', 'increases']
        ]:
            try:
                combined[combined_key].extend(run_data[run_key][:n_trials])
            except KeyError:
                pass

    combined['cues'] = np.array(combined['cues'])
    combined['trials_classification'] = np.array(combined['trials_classification'])
    return combined


def cells_by_trials(day, trials_onsets):
    """Cut the normalized activity of every cell into trials, run by run.

    The runs are sorted by name so that they line up with the inputs
    dictionaries, which come from the day's own run folders in the same order.

    A run that was stopped before its last trial began keeps only the onsets it
    actually reached. The frames before the first onset and after the last one
    are not trials, so they are dropped.
    """
    data_dir = day.find_in_dir(day.data_dir_path, FILE_TYPE)
    if not isdir(data_dir):
        raise NotADirectoryError(f'{data_dir} is not the normalized activity folder of {day.name}')
    data_runs = sorted([join(data_dir, file) for file in listdir(data_dir) if FILE_TYPE in file])
    all_runs_loaded = [np.load(run_path) for run_path in data_runs]

    if len(all_runs_loaded) != len(trials_onsets):
        raise ValueError(
            f'{day.name}: {len(all_runs_loaded)} normalized runs but {len(trials_onsets)} inputs dictionaries')

    final_trials_onsets = []
    for i in range(len(trials_onsets)):
        actual_length = len(all_runs_loaded[i][0])
        current_trials_onsets = trials_onsets[i]
        if current_trials_onsets[-1] < actual_length:
            final_trials_onsets.append(trials_onsets[i])
        else:
            fixed_onset = [o for o in trials_onsets[i] if o < actual_length]
            final_trials_onsets.append(fixed_onset)

    all_day_trials = []
    for cell_i in range(len(all_runs_loaded[0])):
        cell_by_trials = []
        for run_i in range(len(trials_onsets)):
            run = all_runs_loaded[run_i][cell_i]
            cell_by_trials.extend(np.split(run, final_trials_onsets[run_i], axis=0)[1:-1])
        all_day_trials.append(cell_by_trials)
    trials_per_run = [len(t) - 1 for t in final_trials_onsets]
    return all_day_trials, trials_per_run


def combine_day(day):
    """Save the activity and the behaviour of one day as a single dictionary."""
    save_path = join(day.data_dir_path, f'{day.mouse_name}_{day.name}_{day.data_dict_name}')

    data_dicts, _ = day.load_inputs_dict_per_run()
    cells_data_by_trials, trials_per_run = cells_by_trials(day, [d['trials_onsets'] for d in data_dicts])

    all_data_combined = combine_all_runs_inputs(data_dicts, trials_per_run)
    if len(all_data_combined['cues']) != len(cells_data_by_trials[0]):
        raise ValueError(
            f'{day.name}: {len(all_data_combined["cues"])} behaviour trials '
            f'but {len(cells_data_by_trials[0])} activity trials')

    all_data_combined['cells'] = cells_data_by_trials
    all_data_combined['trials_per_run'] = trials_per_run

    np.save(save_path, all_data_combined)
    print(f'finished processing {day.mouse_name} {day.name}')


def main():
    for mouse_dict in ALL_MICE:
        for experiment in EXPERIMENTS:
            if experiment in mouse_dict.keys():
                mouse = Mouse(mouse_dict, mouse_dict[experiment])
                for day in mouse.days:
                    combine_day(day)


if __name__ == '__main__':
    main()
