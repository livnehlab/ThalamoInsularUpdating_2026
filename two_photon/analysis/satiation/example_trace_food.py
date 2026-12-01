"""Example single-cell responses to food at the start of the two sessions of day 1.

Part of the satiation analyses. For one mouse of the food consumption experiment
with optogenetic inhibition, plots the mean baseline-subtracted response of a
cell over the first ate trials of day 1a and of day 1b, with its SEM. Runs either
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
REWARD = 'food'
DAYS = f'opto_{REWARD}_days'
WEEK = f'opto_{REWARD}_week'

PATH = join(RESULTS_PATH, 'satiation', 'single_cells')
# True plots CELL alone, False plots the first N_CELLS cells
SINGLE_CELL = True
CELL = 148
N_CELLS = 200
# Trials averaged at the start of each session
N_TRIALS = 20


class SingleCellsResponse(ExperimentConstants):
    """Mean food responses of single cells of one mouse, day 1a against day 1b."""

    def __init__(self, mouse, reward, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.mouse = mouse
        self.week = mouse.week
        self.days = mouse.days
        self.sec_hz = mouse.sec_hz
        self.analyzer = MainAnalyzer(self.sec_hz)
        self.reward = reward
        self.colors = ['darkred', 'lightcoral']
        self.n_trials = N_TRIALS
        self.path = PATH if SINGLE_CELL else join(PATH, self.mouse.name)

    def cell_mean_response(self, index, cell):
        """Mean and SEM of one cell over the first N_TRIALS of the given trials, baseline subtracted."""
        trials = pd.DataFrame([cell[i] for i in index])
        bl_sub = trials.sub(trials.iloc[:, :self.analyzer.frames_pre_trial].mean(axis=1), axis=0)
        start_day_mean = bl_sub.iloc[:self.n_trials].mean(axis=0)[:-2 * self.sec_hz]
        start_day_sem = bl_sub.iloc[:self.n_trials].std(axis=0, ddof=0)[:-2 * self.sec_hz] / np.sqrt(self.n_trials)
        return start_day_mean, start_day_sem

    def visualize(self, response_a, response_b, cell):
        """Plot the two mean responses of one cell with their SEM, with the cue marked."""
        labels = ['start', 'end']
        cue_onset = self.analyzer.frames_pre_trial

        plt.figure(figsize=(21, 18))
        plt.suptitle(f'{self.mouse.name} {self.reward} responses, Cell {cell}', fontsize=30)

        for i, response in enumerate([response_a, response_b]):
            plt.plot(response[0], label=labels[i], color=self.colors[i])
            plt.fill_between(
                np.arange(len(response[0])), response[0] - response[1], response[0] + response[1],
                color=self.colors[i], alpha=0.3)
            plt.legend(fontsize=20)
            plt.axvline(cue_onset, color='black', linestyle='--')
            plt.axvline(cue_onset + self.analyzer.cue_frames, color='black', linestyle='--')

        plt.savefig(join(self.path, f'{self.mouse.name}_cell_{cell}.svg'))
        plt.savefig(join(self.path, f'{self.mouse.name}_cell_{cell}.jpg'))
        plt.close()

    def day_response(self, day):
        """Mean response of CELL, or of each of the first N_CELLS cells, on the ate trials of a day."""
        index = np.load(join(self.week.data_dir_path, 'food_consumption_onsets.npy'),
                        allow_pickle=True)[()][day.name]['ate_index']
        if SINGLE_CELL:
            cell = self.analyzer.min_max_single_cell(day.load_data_dict()['cells'][CELL])
            return self.cell_mean_response(index, cell)

        cells = self.analyzer.min_max_normalization(day.load_data_dict()['cells'][:N_CELLS])
        with Pool() as pool:
            return pool.starmap(self.cell_mean_response, [(index, cell) for cell in cells])

    def run(self):
        """Plot day 1a against day 1b, for CELL or for each of the first N_CELLS cells."""
        daya_response = self.day_response(self.days[0])
        dayb_response = self.day_response(self.days[1])
        if SINGLE_CELL:
            self.visualize(daya_response, dayb_response, CELL)
            return

        with Pool() as pool:
            pool.starmap(self.visualize, [(daya_response[i], dayb_response[i], i) for i in range(len(daya_response))])


def main():
    """Plot the example responses of MOUSE."""
    mouse = Mouse(MOUSE, MOUSE[DAYS], MOUSE[WEEK])
    process = SingleCellsResponse(mouse, REWARD)
    process.run()
    print('Done')


if __name__ == '__main__':
    main()
