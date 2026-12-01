"""Build the per-day inter-trial (ITI) activity dictionary of each mouse.

For every day of the chosen week, keeps the neutral trials with no licking at
their end, and stores the normalized activity of every cell during the ITI of
those trials. The result is saved as '<mouse>_iti_dict.npy' in the 'axes'
folder of the week.

Can be applied to any week, e.g. the needs week or one of the
optogenetic inhibition weeks: set DAYS and WEEK accordingly.
"""
import numpy as np
from os.path import join

from core.config import *
from core.mouse import Mouse
from core.experiment_constants import ExperimentConstants
from analysis.axes.axes_analyzer import AxesAnalyzer

MICE = ALL_MICE
DAYS = 'opto_water_days'
WEEK = 'opto_water_week'


class CreateITIDict(ExperimentConstants):
    """Collects the ITI activity of one mouse across the days of a week."""

    def __init__(self, mouse, *args, **kwargs):
        ExperimentConstants.__init__(self, *args, **kwargs)
        self.mouse = mouse
        self.analyzer = AxesAnalyzer(mouse.sec_hz)

    def run(self):
        """Build the ITI dictionary for every day and save it in the week folder."""
        iti_dict = {}
        for day in self.mouse.days:
            iti_df, relevant_trials, all_trials = self.analyzer.find_iti_df(day)
            day_dict = {
                'iti_df': iti_df,
                'relevant_trials': relevant_trials,
                'trials_classification': all_trials,
                'size_iti': self.analyzer.iti_slice,
            }
            iti_dict[day.name] = day_dict

        np.save(join(self.mouse.week.data_dir_path, 'axes', f'{self.mouse.name}_iti_dict.npy'), iti_dict)


def main():
    """Build the ITI dictionary for every mouse that has the chosen week."""
    for mouse_path in MICE:
        if WEEK in mouse_path.keys():
            mouse = Mouse(mouse_path, mouse_path[DAYS], mouse_path[WEEK])
            process = CreateITIDict(mouse)
            process.run()
            print(f'finished processing {mouse.name}')


if __name__ == '__main__':
    main()
