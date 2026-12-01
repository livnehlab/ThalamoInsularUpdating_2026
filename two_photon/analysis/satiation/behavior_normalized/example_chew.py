"""Example traces of licking, jaw movement and chewing on single food trials.

Part of the behaviour-normalized satiation analyses. Plots, for the first ate
trials of one mouse's first food day, the pellet licks, the bb_up trace and the
chewing movements together, aligned to cue onset, to illustrate the behaviour
the chewing analysis matches on.
"""
import numpy as np
from os.path import join
import matplotlib.pyplot as plt

from core.config import *
from core.mouse import Mouse
from core.experiment_constants import ExperimentConstants

plt.rcParams['svg.fonttype'] = 'none'

MICE = [MOUSE_YP83]
DAYS = 'opto_food_days'
WEEK = 'opto_food_week'

PATH = join(RESULTS_PATH, 'satiation', 'behavior', 'example_chew')
N_EXAMPLE_TRIALS = 12


class ExampleChew(ExperimentConstants):
    """Example behaviour traces of single food trials of one mouse."""

    def __init__(self, mouse, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.mouse = mouse
        self.days = [d for d in self.mouse.days if d.name[-1] != 'b']
        self.data_dir = mouse.week.data_dir_path
        self.sec_hz = mouse.sec_hz

    def find_chewing_movements(self, day):
        """Chewing movements of every trial of a day."""
        return day.main_analyzer.find_movement_trials(day)

    def visualize(self, i_trial, licks, up_bb, chewing):
        """Plot the three traces of one trial, in seconds from cue onset, with the cue marked."""
        n_frames = min(len(licks), len(up_bb), len(chewing))

        baseline_frames = self.days[0].main_analyzer.frames_pre_trial
        time = (np.arange(n_frames) - baseline_frames) / self.sec_hz

        plt.figure()
        plt.title(f'{self.mouse.name}, {self.days[0].name}, trial: {i_trial}')
        plt.plot(time, licks[:n_frames], label='licks')
        plt.plot(time, up_bb[:n_frames], label='up_bb')
        plt.plot(time, chewing[:n_frames], label='chewing')
        plt.axvline(x=0, color='black')
        plt.axvline(x=self.cue_duration, color='black')
        plt.xticks(np.arange(time[0], time[-1] + 1, 2))
        plt.xlabel('Time (s)')
        plt.legend()
        plt.savefig(join(PATH, f'{self.mouse.name}_{self.days[0].name}_trial_{i_trial}.jpg'))
        plt.savefig(join(PATH, f'{self.mouse.name}_{self.days[0].name}_trial_{i_trial}.svg'))
        plt.close()

    def run(self):
        """Plot the first N_EXAMPLE_TRIALS ate trials of the first run of the first day."""
        day = self.days[0]
        day_data = day.load_data_dict()
        inputs_dict = day.load_inputs_dict_per_run()[0][0]
        n_trials = len(inputs_dict['cues'])
        chewing = self.find_chewing_movements(day)
        ate_trials = [i for i in np.where(day_data['trials_classification'] == day.ate)[0] if i < n_trials]
        for i in ate_trials[:N_EXAMPLE_TRIALS]:
            self.visualize(i, day_data['pellet_licks'][i], inputs_dict['bb_up'][i], chewing[i])


def main():
    """Plot the example trials of every mouse in MICE."""
    for mouse_dict in MICE:
        mouse = Mouse(mouse_dict, mouse_dict[DAYS], mouse_dict[WEEK])
        ExampleChew(mouse).run()


if __name__ == '__main__':
    main()
