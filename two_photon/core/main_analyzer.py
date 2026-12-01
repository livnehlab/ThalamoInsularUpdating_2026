"""MainAnalyzer, the analysis steps shared by the analysis scripts.

Part of core/. Every Day builds one from its frame rate, and scripts use it
through day.main_analyzer.
"""

import numpy as np
import pandas as pd
from os import listdir
from multiprocessing import Pool
from os.path import join, dirname
from sklearn.preprocessing import MinMaxScaler

from .experiment_constants import ExperimentConstants
from .run import Run

ROI_RADIUS = 6  # pixels, radius of the disk each cell is drawn as


class MainAnalyzer(ExperimentConstants):
    """Analysis steps shared by the analysis scripts.

    Holds the trial timing in frames, derived from the frame rate of the
    recording, and the routines that every script needs: normalizing cell
    activity, translating opto trial types back and forth between their light and
    regular forms, reading the increases, drawing cells onto the field of view,
    and reading the orofacial movements.
    """

    def __init__(self, sec_hz, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.sec_hz = sec_hz
        self.frames_pre_trial = int(self.sec_hz * self.sec_pre_trial)
        self.cue_frames = int(self.sec_hz * self.cue_duration)

    @staticmethod
    def load_trials_by_index(index, cell_data):
        """The trials of one cell listed in index, as a dataframe of one row per trial."""
        if len(index) > 0:
            return pd.DataFrame([cell_data[i] for i in index])
        return []

    def min_max_single_cell(self, cell_data):
        """Scale the trials of one cell to its own activity range.

        The range is taken between the 1st and 99th percentile of the whole cell,
        so that a single extreme frame does not flatten everything else.
        """
        cell_activity = np.hstack(cell_data)
        max_percentage_value = np.percentile(cell_activity, 99)
        min_percentage_value = np.percentile(cell_activity, 1)
        normalized_cell_activity = [(trial - min_percentage_value) / (max_percentage_value - min_percentage_value)
                                    for trial in cell_data]
        return normalized_cell_activity

    def min_max_normalization(self, cells_data):
        """Normalize every cell, one process per cell.

        Because this opens a process pool, the script calling it has to guard its
        entry point with `if __name__ == '__main__':`. Without that guard each
        worker re-imports the calling script and tries to open a pool of its own.
        """
        with Pool() as pool:
            return pool.map(self.min_max_single_cell, cells_data)

    def change_to_regular_opto_cues(self, day, cues):
        """Replace the light cues of an opto session with their regular equivalents.

        Lets trials of a light session be compared against trials of a regular
        one, where the same event carries a different cue code.
        """
        adapted_cues = []
        for cue in cues:
            if cue == day.fluid_light_signal:
                adapted_cues.append(day.fluid_signal)
            elif cue in [day.pellet_light_signal, day.pellet_light_off_signal, day.pellet_light_O_signal]:
                adapted_cues.append(day.pellet_signal)
            elif cue in [day.neutral_light_signal, day.neutral_light_off_signal, day.neutral_light_omission_signal]:
                adapted_cues.append(day.neutral_signal)
            else:
                adapted_cues.append(cue)
        return np.array(adapted_cues)

    def fix_opto_trials_classification(self, day, trials_types):
        """Mark each trial of an opto session by the state of the light.

        Between the first and the last opto trigger the light alternates on and
        off, so every trial there is relabelled either as a light trial or as a
        between-light trial. Trials before the first trigger and after the last
        one keep their regular type.
        """
        opto_triggers = np.where(trials_types == day.opto_trigger)[0]
        start_light = opto_triggers[0]
        end_light = opto_triggers[-1]
        adapted_trials_types = trials_types.copy()

        for i in range(start_light, end_light + 1):
            trial_type = trials_types[i]
            light_on = len([o for o in opto_triggers if o < i]) % 2 == 1
            for no_light_trial, light_on_trial, between_light_trial in [
                [day.drank, day.drank_light, day.drank_between_light],
                [day.not_drank, day.not_drank_light, day.not_drank_between_light],
                [day.omission_water, day.omission_fluid_light, day.omission_fluid_between_light],
                [day.neutral, day.neutral_light, day.neutral_between_light],
                [day.ate, day.ate_light, day.ate_between_light],
                [day.not_ate, day.not_ate_light, day.not_ate_between_light],
                [day.not_ate_licked, day.not_ate_light, day.not_ate_between_light],
                [day.omission_food_taste, day.ate_light, day.ate_between_light],
                [day.omission_pellet, day.omission_pellet_light, day.omission_pellet_between_light]
            ]:
                if trial_type == no_light_trial:
                    if light_on:
                        adapted_trials_types[i] = light_on_trial
                    else:
                        adapted_trials_types[i] = between_light_trial
                    break
        return adapted_trials_types

    def change_to_regular_opto_trials(self, day, trials):
        """Strip the light state back off the trial types of an opto session.

        The reverse of fix_opto_trials_classification, so that light and
        between-light trials can be counted together with the regular ones.
        """
        adapted_cues = []
        for trial in trials:
            # water trials
            if trial in [day.drank_light, day.drank_between_light]:
                adapted_cues.append(day.drank)
            elif trial in [day.not_drank_light, day.not_drank_between_light]:
                adapted_cues.append(day.not_drank)
            elif trial in [day.omission_fluid_light, day.omission_fluid_between_light]:
                adapted_cues.append(day.omission_water)

            # food trials
            elif trial in [day.ate_light, day.ate_between_light]:
                adapted_cues.append(day.ate)
            elif trial in [day.not_ate_light, day.not_ate_between_light]:
                adapted_cues.append(day.not_ate)
            elif trial in [day.omission_pellet_light, day.omission_pellet_between_light]:
                adapted_cues.append(day.omission_pellet)

            # neutral trials
            elif trial in [day.neutral_light, day.neutral_between_light]:
                adapted_cues.append(day.neutral)
            else:
                adapted_cues.append(trial)
        return np.array(adapted_cues)

    def load_increase(self, day, day_data):
        """The frame at which the mouse took the food, for every trial of the day.

        The increases were saved per run during preprocessing. On a day where no
        run is flagged as having no increases, they are read out of day_data and
        anything found earlier than four seconds into the trial is dropped, being
        too early to be a real one. On a day with a flagged run, they are read run
        by run instead: a flagged run falls back to the last frame where the pellet
        was still seen, and the other runs keep their increases as saved.

        The day's trial classification is returned alongside them, so that callers
        always receive the same pair.
        """
        trials_classification = np.array(day_data['trials_classification'])
        runs = [Run(path, self.sec_hz) for path in day.runs_paths]

        if any(run.no_increases for run in runs):
            # No early-increase check here: on these days the increases are
            # always well past the cue.
            increases = []
            data_dicts, _ = day.load_inputs_dict_per_run()
            for i, run in enumerate(runs):
                if run.no_increases:
                    for trial in data_dicts[i]['pellet_y']:
                        y_frames = np.where(np.array(trial) > 0)[0]
                        increases.append(y_frames[-1] if sum(y_frames) else None)
                else:
                    increases.extend(data_dicts[i]['increases'])
            return increases, trials_classification

        correct_increases = []
        for increase in day_data['increases']:
            if increase is None or increase < self.frames_pre_trial + self.cue_frames:
                correct_increases.append(None)
            else:
                correct_increases.append(increase)
        return correct_increases, trials_classification

    def load_brain_rois(self, day):
        """Draw every accepted cell of a day onto its own image of the field of view.

        Each cell becomes a disk of the same radius around the centre of its ROI,
        so that comparisons are not affected by cell size.
        """
        rois, iscell, ops = day.load_suite2p_output(['stat.npy', 'iscell_final.npy', 'ops.npy'])
        relevant_cells = [i for i in range(len(rois)) if iscell[i][0] == 1.0]
        ops_dict = ops[()]
        xpix = ops_dict['Lx']
        ypix = ops_dict['Ly']
        cells_coordinates = []

        for cell in relevant_cells:
            new_matrix = np.zeros([xpix, ypix])
            center_x = int(np.mean(rois[cell]['xpix']))
            center_y = int(np.mean(rois[cell]['ypix']))
            y_grid, x_grid = np.ogrid[:ypix, :xpix]
            mask = (x_grid - center_x) ** 2 + (y_grid - center_y) ** 2 <= ROI_RADIUS ** 2
            new_matrix[mask] = 1
            cells_coordinates.append(new_matrix)

        return cells_coordinates

    @staticmethod
    def find_run_rois(run_path):
        """Movement trace of one run, read from its facemap output and scaled to its own range."""
        facemap_path = [join(run_path, f) for f in listdir(run_path) if f.endswith('_facemap_proc.npy')][0]
        rois_data = np.load(facemap_path, allow_pickle=True)[()]
        mot_svd = rois_data['motSVD']
        roi_data = mot_svd[1]
        mean_3_comp = np.abs(roi_data[:, :3]).mean(axis=1)
        mean_3_comp = mean_3_comp.reshape(-1, 1)
        normalized = MinMaxScaler(feature_range=(0, 1)).fit_transform(mean_3_comp)
        return np.hstack(normalized)

    def find_movement_trials(self, day):
        """Movement trace of every trial of the day, without what was recorded outside the trials."""
        inputs, paths = day.load_inputs_dict_per_run()
        movements = []
        for i in range(len(paths)):
            input_dict = inputs[i]
            path = dirname(paths[i])
            mot_svd = self.find_run_rois(path)

            trials_onsets = input_dict['trials_onsets']
            orofacial_trials = np.split(mot_svd, trials_onsets)[1:-1]
            movements.extend(orofacial_trials)
        return movements

    def rearrange_cells_without_baseline(self, cells):
        """Shift every trial so that it starts at the cue instead of at the baseline.

        Each trial keeps its own activity from the cue onwards, followed by the
        baseline of the trial after it.
        """
        return [[np.hstack([cell[trial][self.sec_hz * 2:], cell[trial + 1][:self.sec_hz * 2]])
                 for trial in range(len(cell) - 1)] for cell in cells]
