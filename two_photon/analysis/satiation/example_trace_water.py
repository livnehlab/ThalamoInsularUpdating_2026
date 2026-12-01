"""Example single-cell responses to water at the start and end of day 1.

Part of the satiation analyses. For one mouse of the water consumption experiment
with optogenetic inhibition, plots the mean baseline-subtracted response of a
cell over the first and the last drank trials of day 1, with its SEM. Runs either
one chosen cell, or the first N_CELLS cells in parallel.
"""
import numpy as np
import pandas as pd
from os.path import join
import matplotlib.pyplot as plt
from multiprocessing import Pool

from core.config import *
from core.mouse import Mouse
from core.main_analyzer import MainAnalyzer
from core.experiment_constants import ExperimentConstants

plt.rcParams['svg.fonttype'] = 'none'

MOUSE = MOUSE_YP82
REWARD = 'water'
DAYS = f'opto_{REWARD}_days'
WEEK = f'opto_{REWARD}_week'

PATH = join(RESULTS_PATH, 'satiation', 'single_cells')
# True plots CELL alone, False plots the first N_CELLS cells
SINGLE_CELL = True
CELL = 28
N_CELLS = 200
# Trials averaged at the start and at the end of the day
N_TRIALS = 20


class SingleCellsResponse(ExperimentConstants):
    """Mean water responses of single cells of one mouse, start against end of day 1."""

    def __init__(self, mouse, reward, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.mouse = mouse
        self.week = mouse.week
        self.days = mouse.days
        self.sec_hz = mouse.sec_hz
        self.analyzer = MainAnalyzer(self.sec_hz)
        self.reward = reward
        self.colors = ['darkblue', 'lightblue']
        self.n_trials = N_TRIALS
        self.path = PATH if SINGLE_CELL else join(PATH, self.mouse.name)

    def cell_mean_response(self, index, cell):
        """Mean and SEM of one cell over the first and the last N_TRIALS of the given trials, baseline subtracted."""
        trials = pd.DataFrame([cell[i] for i in index])
        bl_sub = trials.sub(trials.iloc[:, :self.analyzer.frames_pre_trial].mean(axis=1), axis=0)
        start_day_mean = bl_sub.iloc[:self.n_trials].mean(axis=0)[:-2 * self.sec_hz]
        start_day_sem = bl_sub.iloc[:self.n_trials].std(axis=0, ddof=0)[:-2 * self.sec_hz] / np.sqrt(self.n_trials)
        end_day_mean = bl_sub.iloc[-self.n_trials:].mean(axis=0)[:-2 * self.sec_hz]
        end_day_sem = bl_sub.iloc[-self.n_trials:].std(axis=0, ddof=0)[:-2 * self.sec_hz] / np.sqrt(self.n_trials)
        return [start_day_mean, start_day_sem], [end_day_mean, end_day_sem]

    def visualize(self, response, cell):
        """Plot the start and end mean responses of one cell with their SEM, with the cue marked."""
        labels = ['start', 'end']
        cue_onset = self.analyzer.frames_pre_trial

        plt.figure(figsize=(21, 18))
        plt.suptitle(f'{self.mouse.name} {self.reward} responses, Cell {cell}', fontsize=30)

        for i in range(2):
            plt.plot(response[i][0], label=labels[i], color=self.colors[i])
            plt.fill_between(
                np.arange(len(response[i][0])), response[i][0] - response[i][1], response[i][0] + response[i][1],
                color=self.colors[i], alpha=0.3)
            plt.legend(fontsize=20)
            plt.axvline(cue_onset, color='black', linestyle='--')
            plt.axvline(cue_onset + self.analyzer.cue_frames, color='black', linestyle='--')

        plt.savefig(join(self.path, f'{self.mouse.name}_cell_{cell}.svg'))
        plt.close()

    def day_response(self, day):
        """Start and end responses of CELL, or of each of the first N_CELLS cells, on the drank trials of a day."""
        index = np.load(join(self.week.data_dir_path, 'water_licks_onsets.npy'),
                        allow_pickle=True)[()][day.name]['drank_index']
        if SINGLE_CELL:
            cell = self.analyzer.min_max_single_cell(day.load_data_dict()['cells'][CELL])
            return self.cell_mean_response(index, cell)

        cells = self.analyzer.min_max_normalization(day.load_data_dict()['cells'][:N_CELLS])
        with Pool() as pool:
            return pool.starmap(self.cell_mean_response, [(index, cell) for cell in cells])

    def run(self):
        """Plot the start against the end of day 1, for CELL or for each of the first N_CELLS cells."""
        day_response = self.day_response(self.days[0])
        if SINGLE_CELL:
            self.visualize(day_response, CELL)
            return

        with Pool() as pool:
            pool.starmap(self.visualize, [(day_response[i], i) for i in range(len(day_response))])


def main():
    """Plot the example responses of MOUSE."""
    mouse = Mouse(MOUSE, MOUSE[DAYS], MOUSE[WEEK])
    process = SingleCellsResponse(mouse, REWARD)
    process.run()
    print('Done')


if __name__ == '__main__':
    main()
