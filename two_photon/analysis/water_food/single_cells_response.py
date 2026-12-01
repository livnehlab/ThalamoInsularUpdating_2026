"""Mean response of a cell to the water and the food reward, across the needs week.

Sits in water_food/. Draws one figure per cell, the water days in one panel and the
food days in the other, each trace the mean over trials with its standard error.
Runs either on one chosen cell or on the first cells of the mouse, by SINGLE_CELL.
"""
import numpy as np
import pandas as pd
from os.path import join
import matplotlib.pyplot as plt
from multiprocessing import Pool

from core.config import *
from core.mouse import Mouse
from core.main_analyzer import MainAnalyzer

MOUSE = MOUSE_YP79
DAYS = 'needs_days'
WEEK = 'needs_week'

# Draw the one cell named in CELL, rather than every cell of the mouse
SINGLE_CELL = True
CELL = 126

# A mouse holds around a thousand cells, far more than can be looked through, so
# the all cells mode stops after the first of them
MAX_CELLS = 300

MAX_TRIALS = 20  # only the first trials of a session are used, while the motivation of the mouse is still high
MIN_TRIALS = 10  # a reward the mouse took on this many trials or fewer is not plotted


class SingleCellsResponse:
    """The reward responses of one mouse, cell by cell, over the days of the week."""

    def __init__(self, mouse):
        self.mouse = mouse
        self.days = mouse.days
        self.sec_hz = mouse.sec_hz
        self.main_analyzer = MainAnalyzer(self.sec_hz)
        self.save_path = join(RESULTS_PATH, 'water_food', 'single_cells')

    def cell_mean_response(self, index, cell):
        """The mean trace of one cell over the trials in index, with its standard error.

        Every trial is first baseline subtracted by its own pre-trial mean.
        """
        trials = pd.DataFrame([cell[i] for i in index])
        bl_sub = trials.sub(trials.iloc[:, :self.main_analyzer.frames_pre_trial].mean(axis=1), axis=0)
        return (bl_sub.mean(axis=0)[:-2 * self.sec_hz],
                bl_sub.std(axis=0, ddof=0)[:-2 * self.sec_hz] / np.sqrt(len(index)))

    def load_cells(self, day_data):
        """The cells of one day to run on, normalised to their own activity range."""
        if SINGLE_CELL:
            return [self.main_analyzer.min_max_single_cell(day_data['cells'][CELL])]
        return self.main_analyzer.min_max_normalization(day_data['cells'][:MAX_CELLS])

    def day_response(self, day):
        """The water and the food response of every cell of one day.

        A reward the mouse took on MIN_TRIALS trials or fewer comes back as an empty
        list, so that day is left out of the figure.
        """
        day_data = day.load_data_dict()
        classification = day_data['trials_classification']
        cells = self.load_cells(day_data)

        index_drank = np.where(classification == day.drank)[0][:MAX_TRIALS]
        index_ate = np.where(classification == day.ate)[0][:MAX_TRIALS]

        drank_responses, ate_responses = [], []
        with Pool() as pool:
            if len(index_drank) > MIN_TRIALS:
                drank_responses = pool.starmap(self.cell_mean_response,
                                               [(index_drank, cell) for cell in cells])
            if len(index_ate) > MIN_TRIALS:
                ate_responses = pool.starmap(self.cell_mean_response,
                                             [(index_ate, cell) for cell in cells])

        return drank_responses, ate_responses

    @staticmethod
    def cell_traces(all_days, cell_i):
        """The six traces of one cell, with None where that day was left out."""
        return [day[cell_i] if cell_i < len(day) else None for day in all_days]

    def visualize(self, traces, cell):
        """Draw and save the water panel and the food panel of one cell."""
        water_colors = ['blue', 'darkblue', 'lightblue']
        labels_water = ['day1', 'day2', 'day3']
        ate_colors = ['lightcoral', 'red', 'darkred']
        labels_ate = ['day1', 'day3', 'day4']

        drawn = [trace for trace in traces if trace is not None]
        max_value = max([max(trace[0]) for trace in drawn]) + 0.2
        min_value = min([min(trace[0]) for trace in drawn]) - 0.2

        plt.figure(figsize=(21, 18))
        plt.suptitle(f'{self.mouse.name} Cell {cell}', fontsize=30)

        panels = [('Water Responses', traces[:3], labels_water, water_colors),
                  ('Food Responses', traces[3:], labels_ate, ate_colors)]

        for panel_i, (title, panel_traces, labels, colors) in enumerate(panels):
            plt.subplot(2, 1, panel_i + 1)
            plt.title(title, fontsize=25)
            for trace, label, color in zip(panel_traces, labels, colors):
                if trace is None:
                    continue
                plt.plot(trace[0], label=label, color=color)
                plt.fill_between(np.arange(len(trace[0])), trace[0] - trace[1], trace[0] + trace[1],
                                 color=color, alpha=0.3)
            plt.legend(fontsize=20)
            plt.axvline(self.main_analyzer.frames_pre_trial, color='black', linestyle='--')
            plt.axvline(self.main_analyzer.frames_pre_trial + self.main_analyzer.cue_frames,
                        color='black', linestyle='--')
            plt.ylim(min_value, max_value)

        plt.savefig(join(self.save_path, f'{self.mouse.name}_cell_{cell}.svg'))
        plt.close()

    def run(self):
        """Gather the days of the week and draw the cells asked for."""
        water1, food1 = self.day_response(self.days[0])
        water2, _ = self.day_response(self.days[1])
        water3, food3 = self.day_response(self.days[2])
        _, food4 = self.day_response(self.days[3])

        all_days = [water1, water2, water3, food1, food3, food4]

        if SINGLE_CELL:
            self.visualize(self.cell_traces(all_days, 0), CELL)
            return

        n_cells = max([len(day) for day in all_days])
        with Pool() as pool:
            pool.starmap(self.visualize,
                         [(self.cell_traces(all_days, cell_i), cell_i) for cell_i in range(n_cells)])


def main():
    """Draw the reward responses of the chosen mouse."""
    mouse = Mouse(MOUSE, MOUSE[DAYS], MOUSE[WEEK])
    process = SingleCellsResponse(mouse)
    process.run()
    print('Done')


if __name__ == '__main__':
    main()
