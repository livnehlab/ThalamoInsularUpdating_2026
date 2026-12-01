"""Control-day and opto-day manifold clusters of one mouse, by trial type.

Reads the clusters split into trials by opto_trial_split, and relabels the trials
of each day by the state of the light. Selects four groups of trials on each day:
reward trials with the light, reward trials before the first light, neutral
trials with the light and neutral trials before the first light. Called by
opto_days_processing, which plots them as heatmaps, and used as a loader by
opto_clusters_distribution.
"""
import numpy as np
import pandas as pd
from os.path import join
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

from core.experiment_constants import ExperimentConstants
from analysis.manifold.manifold_visualizer import COLOR_MAP

plt.rcParams['svg.fonttype'] = 'none'


class OptoTrialTypes(ExperimentConstants):
    """Trials of the control day and the opto day of one mouse, grouped by light and trial type.

    bin_value is the bin size, in frames, the manifolds were built with. Only
    needed when plotting, as is figure_path.
    """

    def __init__(self, mouse, reward, isomap=False, do_visualize=True, figure_path=None, bin_value=None):
        super().__init__()
        self.mouse = mouse
        self.days = [d for d in self.mouse.days if d.name[-1] != 'b']
        self.week_data = mouse.week.data_dir_path
        self.sec_hz = mouse.days[0].sec_hz
        self.reward = reward
        self.isomap = isomap
        self.do_visualize = do_visualize
        self.figure_path = figure_path
        self.bin_value = bin_value

    def select_trials_by_index(self, day, clusters_trials):
        """Clusters of the four trial groups of one day, one DataFrame per group, one row per trial.

        Trials beyond the ones kept in the manifold are skipped.
        """
        trials = day.main_analyzer.fix_opto_trials_classification(day, day.load_data_dict()['trials_classification'])
        opto_triggers = np.where(trials == day.opto_trigger)[0]
        relevant_trials = np.array([v for i, v in enumerate(trials) if v != day.opto_trigger and i < opto_triggers[-1]])

        if self.reward == 'water':
            reward_light_trials = [i for i in np.where(
                (relevant_trials == day.drank_light) | (relevant_trials == day.drank_between_light))[0]]
            reward_no_light_trials = [i for i in np.where(relevant_trials == day.drank)[0] if i < opto_triggers[0]]
        else:
            reward_light_trials = [i for i in np.where(
                (relevant_trials == day.ate_light) | (relevant_trials == day.ate_between_light))[0]]
            reward_no_light_trials = [i for i in np.where(relevant_trials == day.ate)[0] if i < opto_triggers[0]]
        neutral_light_trials = [
            i for i in np.where(
                (relevant_trials == day.neutral_light) | (relevant_trials == day.neutral_between_light))[0]]
        neutral_no_light_trials = [i for i in np.where(relevant_trials == day.neutral)[0] if i < opto_triggers[0]]

        indexes = [reward_light_trials, reward_no_light_trials, neutral_light_trials, neutral_no_light_trials]
        max_len = len(clusters_trials)
        clusters = [pd.DataFrame([clusters_trials[i] for i in index if i < max_len]) for index in indexes]
        return clusters

    def visualize(self, control, opto):
        """Plot the four trial groups of both days as heatmaps, one row per trial."""
        if self.reward == 'water':
            reward_name = 'drank'
        else:
            reward_name = 'ate'
        trials_names = [
            f'{reward_name} light', f'{reward_name} before light', 'neutral light', 'neutral before light']

        cue_bin = self.sec_pre_trial * self.sec_hz / self.bin_value
        cue_end_bin = (self.sec_pre_trial + self.cue_duration) * self.sec_hz / self.bin_value

        cmap = ListedColormap([COLOR_MAP[i] for i in sorted(COLOR_MAP.keys())])
        plt.figure(figsize=(30, 20))
        plt.suptitle(f'{self.mouse.name} {self.reward} clusters by trials', fontsize=30)
        for i in range(4):
            plt.subplot(2, 4, i + 1)
            plt.title(f'Control- {trials_names[i]}', fontsize=25)
            plt.imshow(control[i], cmap=cmap, interpolation='nearest', aspect='auto', vmin=0, vmax=7)
            plt.colorbar(label='Value')
            plt.axvline(x=cue_bin, linewidth=2, color='black', linestyle='--')
            plt.axvline(x=cue_end_bin, linewidth=2, color='black', linestyle='--')

        for i in range(4):
            plt.subplot(2, 4, i + 5)
            plt.title(f'Opto- {trials_names[i]}', fontsize=25)
            plt.imshow(opto[i], cmap=cmap, interpolation='nearest', aspect='auto', vmin=0, vmax=7)
            plt.colorbar(label='Value')
            plt.axvline(x=cue_bin, linewidth=2, color='black', linestyle='--')
            plt.axvline(x=cue_end_bin, linewidth=2, color='black', linestyle='--')

        plt.savefig(join(self.figure_path, 'heatmaps', f'{self.mouse.name}_{self.reward}_clusters_heatmap.jpg'))
        plt.close()

    def run(self):
        """Return the four trial groups of the control day and the opto day, and plot them if asked."""
        if self.isomap:
            save_name = 'isomap_binned_clusters_by_trials.npy'
        else:
            save_name = 'binned_clusters_by_trials.npy'
        clusters_dict = np.load(join(self.week_data, 'manifold', save_name), allow_pickle=True)[()]

        control_responses = self.select_trials_by_index(self.days[1], clusters_dict['control'])
        opto_responses = self.select_trials_by_index(self.days[2], clusters_dict['opto'])

        if self.do_visualize:
            self.visualize(control_responses, opto_responses)
        return control_responses, opto_responses
