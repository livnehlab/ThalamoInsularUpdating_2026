"""Draw the behavioural inputs of a run, to check the classification by eye.

Two figures are saved per run. The first draws every input along the whole run,
one under the other, for spotting a channel that was not recorded or a run that
drifted. The second draws one figure per trial type, holding only the trials
classified as that type, so that a type collecting the wrong trials shows up as
an input that does not match the rest.
"""
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from os import mkdir
from os.path import join, dirname, isdir
from sklearn.preprocessing import MinMaxScaler

from core.visualizer import Visualizer

# The figures are saved and never shown, so no display is needed
matplotlib.use('Agg')

# The inputs drawn along the whole run, in the order they appear in the figure
RUN_INPUTS = [
    ('licks_water', 'water licks', 'blue'),
    ('licks_pellet', 'pellet licks', 'green'),
    ('bb_up', 'BB up', 'red'),
    ('bb_down', 'BB down', 'orange'),
    ('pellet_y', 'pellet y', 'pink')
]

# The inputs drawn per trial type. The cues are drawn separately, as the outline
# every other input is read against
TRIAL_INPUTS = [
    ('licks_pellet', 'green'),
    ('bb_up', 'yellow'),
    ('bb_down', 'orange'),
    ('pellet_y', 'purple'),
    ('licks_water', 'lightblue')
]

FIG_SIZE = [12, 9]


class BehaviorVisualizer(Visualizer):
    """The figures of the behavioural inputs of one run."""

    def save_behavioral_plots(self, data_dict, run):
        """Save both figures of a run into the figures folder of its day."""
        fig_location = join(dirname(run.path), 'figures')
        trials_types_dir = join(fig_location, f'trials_classification_{run.name[-4:]}')

        isdir(fig_location) or mkdir(fig_location)
        isdir(trials_types_dir) or mkdir(trials_types_dir)

        cues_trials = data_dict['cues_trials']
        self.inputs_representation_plots(
            data_dict, cues_trials, run.name, join(trials_types_dir, f'{run.name}_inputs.jpg'))
        self.show_inputs_by_trials(data_dict, trials_types_dir, cues_trials)

    def inputs_representation_plots(self, data_dict, cues_trials, name, save_path):
        """Draw every input of the run one under the other, along the whole run."""
        inputs = []
        for key, label, color in RUN_INPUTS:
            try:
                values = np.concatenate(data_dict[key])
            except (ValueError, KeyError):
                # An input that was not recorded is left as an empty row
                values = []
            if key == 'pellet_y':
                values = self.scale_to_one(values)
            inputs.append((values, label, color))

        inputs.append((np.concatenate(cues_trials), 'cues', 'grey'))
        inputs.append((data_dict['frames'], 'frames', 'lightblue'))

        plt.figure(figsize=FIG_SIZE)
        plt.suptitle(f'Inputs {name}')
        for i, (values, label, color) in enumerate(inputs):
            plt.subplot(len(inputs), 1, i + 1)
            plt.plot(values, color=color)
            plt.ylabel(label)

        plt.savefig(save_path)
        plt.close()

    def show_inputs_by_trials(self, data_dict, save_path, cues_trials):
        """Draw one figure per trial type, holding only the trials of that type."""
        for trial_type, name in [
            [self.drank, 'drank'],
            [self.not_drank, 'not_drank'],
            [self.ate, 'ate'],
            [self.not_ate, 'not_ate'],
            [self.omission_water, 'omission_water'],
            [self.omission_pellet, 'omission_food'],
            [self.omission_food_taste, 'omission_food_taste'],
            [self.surprise_pellet, 'surprise_pellet'],
            [self.surprise_fluid, 'surprise_fluid'],
            [self.neutral_light, 'neutral_light'],
            [self.neutral_between_light, 'neutral_between_light'],
            [self.drank_light, 'drank_light'],
            [self.drank_between_light, 'drank_between_light'],
            [self.not_drank_light, 'not_drank_light'],
            [self.omission_fluid_light, 'omission_fluid_light'],
            [self.omission_fluid_between_light, 'omission_fluid_between_light'],
            [self.ate_light, 'ate_light'],
            [self.ate_between_light, 'ate_between_light'],
            [self.not_ate_light, 'not_ate_light'],
            [self.not_ate_between_light, 'not_ate_between_light'],
            [self.omission_pellet_light, 'omission_pellet_light'],
            [self.problem, 'problem'],
            [self.not_ate_licked, 'not_ate_licked'],
            [self.neutral, 'neutral']
        ]:
            self.create_trials_type_figs(data_dict, cues_trials, trial_type, name, join(save_path, f'{name}.jpg'))

    def create_trials_type_figs(self, data_dict, cues_trials, trial_type, name, location):
        """Draw the inputs of every trial classified as one type, laid end to end."""
        index = np.where(data_dict['trials_classification'] == trial_type)[0]
        if not len(index):
            return

        plt.figure(figsize=FIG_SIZE)
        plt.suptitle(f'Inputs {name}')
        plt.plot(np.hstack([cues_trials[i] for i in index]), label='cues_trials', color='grey')

        for trial_input, color in TRIAL_INPUTS:
            try:
                values = np.hstack([data_dict[trial_input][i] for i in index])
            except (IndexError, KeyError):
                # An input that was not recorded is left out of the figure
                continue
            if trial_input == 'pellet_y':
                values = self.scale_to_one(values)
            plt.plot(values, label=trial_input, color=color)

        plt.legend()
        plt.savefig(location)
        plt.close()

    @staticmethod
    def scale_to_one(array):
        """Scale a trace to run between 0 and 1, so it can be drawn beside the binary inputs."""
        if not len(array):
            return []
        scaler = MinMaxScaler()
        return scaler.fit_transform(np.array(array).reshape(-1, 1))
