"""Normalize the activity of every cell with a sliding window dF/F.

Runs after the movement artifacts were cleaned, and reads that cleaned activity
rather than the raw suite2p output. For each cell the baseline F0 is the 10th
percentile of a window sliding along the run, and the activity is expressed as
(F - F0) / F0.

One file is written per run, into a folder of its own inside the day.
"""
import numpy as np
import pandas as pd
from os import mkdir
from multiprocessing import Pool
from os.path import join, isdir

from core.config import *
from core.mouse import Mouse
from core.experiment_constants import ExperimentConstants

EXPERIMENTS = ['opto_water_days']

CLEAN_DATA_DIR = 'clean_movement_artifacts'
CLEAN_DATA_FILE = 'clean_data.npy'
F0_QUANTILE = 0.1
OUT_OF_RANGE_VALUE = 50


class CellNormalization(ExperimentConstants):
    """The sliding window dF/F of one day, run by run."""

    def __init__(self, day, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.day = day
        self.sec_hz = self.day.sec_hz
        self.window_fr = int(self.sec_hz * self.sec_dff)
        self.frames_per_run = day.find_frames_per_run()
        self.output_dir = self._create_output_dir()

    def _create_output_dir(self):
        output_dir = join(self.day.data_dir_path, f'{self.day.mouse_name}_{self.day.name}_sw_dff')
        if not isdir(output_dir):
            mkdir(output_dir)
        return output_dir

    @staticmethod
    def load_cleaned_data(day):
        """Load the activity of a day after the movement artifacts were removed."""
        cleaned_data_path = join(day.data_dir_path, CLEAN_DATA_DIR, CLEAN_DATA_FILE)
        return np.load(cleaned_data_path)

    def _save_file(self, array, run_i):
        """Save the normalized activity of one run."""
        file_name = f'{self.day.mouse_name}_{self.day.name}_run{run_i + 1}_sw_dff.npy'
        file_location = join(self.output_dir, file_name)
        np.save(file_location, array)
        print(f'file was saved in {self.output_dir}')

    @staticmethod
    def find_out_of_range_cells(normalized_data):
        """The cells of this run holding a value too extreme to be real.

        Nothing is dropped, the cells are only reported: a cell reaching these
        values usually means its baseline came out near zero, which is worth
        looking at before the day is used.
        """
        high_cells = np.where(normalized_data > OUT_OF_RANGE_VALUE)[0]
        low_cells = np.where(normalized_data < -OUT_OF_RANGE_VALUE)[0]
        return sorted(set(high_cells) | set(low_cells))

    def find_f0(self, cell):
        """The baseline of one cell, as a window sliding along the run.

        The first window has no earlier frames to slide over, so the whole of it
        takes the baseline of that window itself.
        """
        f0 = cell.rolling(window=self.window_fr, min_periods=self.window_fr).quantile(F0_QUANTILE)
        first_window = np.percentile(cell.iloc[0: self.window_fr], F0_QUANTILE * 100)
        f0[:self.window_fr] = first_window
        return list(f0)

    def run(self):
        """Normalize every run of the day, one process per cell.

        Opens a process pool, so a script calling this has to guard its entry
        point with `if __name__ == '__main__':`.
        """
        print('processing..')
        cells_array = self.load_cleaned_data(self.day)
        with Pool() as pool:
            for i in range(len(self.frames_per_run) - 1):
                start_run = self.frames_per_run[i]
                end_run = self.frames_per_run[i + 1]
                run = cells_array[:, start_run: end_run]
                run_df = pd.DataFrame(run)

                f0 = pool.map(self.find_f0, [run_df.iloc[cell] for cell in range(len(run_df))])
                normalized_data = (run - f0) / f0
                out_of_range_cells = self.find_out_of_range_cells(normalized_data)
                if out_of_range_cells:
                    print(f'WARNING run {i + 1}: values beyond {OUT_OF_RANGE_VALUE} dF/F '
                          f'in cells {out_of_range_cells}')
                self._save_file(normalized_data, i)


def normalize_day(day):
    CellNormalization(day).run()


def main():
    for mouse_dict in ALL_MICE:
        for experiment in EXPERIMENTS:
            if experiment in mouse_dict.keys():
                mouse = Mouse(mouse_dict, mouse_dict[experiment])
                for day in mouse.days:
                    normalize_day(day)


if __name__ == '__main__':
    main()
