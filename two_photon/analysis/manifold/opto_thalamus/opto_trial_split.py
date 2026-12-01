"""Split the control-day and opto-day manifold clusters of one mouse into trials.

Called by opto_days_processing once both manifolds are built. Cuts the cluster
labels of each day into trials and saves them to the week folder, under manifold
(binned_clusters_by_trials.npy, or isomap_binned_clusters_by_trials.npy for the
Isomap manifolds), where the other opto_thalamus scripts read them.
"""
import numpy as np
from os.path import join

from core.config import *
from core.experiment_constants import ExperimentConstants
from analysis.manifold.manifold_analyzer import split_by_trials
from analysis.manifold.manifold_visualizer import get_cluster_labels


class OptoTrialSplit(ExperimentConstants):
    """Control-day and opto-day clusters of one mouse, split into trials.

    bin_value is the bin size, in frames, the manifolds were built with.
    """

    def __init__(self, mouse, reward, bin_value, isomap):
        super().__init__()
        self.mouse = mouse
        self.week_data = mouse.week.data_dir_path
        self.reward = reward
        self.bin_value = bin_value
        self.isomap = isomap
        if isomap:
            self.data_path = join(MANIFOLD_PATH, 'opto_isomap')
        else:
            self.data_path = join(MANIFOLD_PATH, 'opto')

    def clusters_by_days(self, data_name, trial_lengths):
        """Split the clusters of one day into trials. trial_lengths is the frame count of each trial."""
        cluster_labels = get_cluster_labels(data_name, self.data_path)
        return split_by_trials(cluster_labels, trial_lengths, self.bin_value)

    def run(self, control_lengths, opto_lengths):
        """Split and save the clusters of the control day and the opto day."""
        if self.isomap:
            data_name_control = f'{self.mouse.name}_control_{self.reward}_isomap'
            data_name_opto = f'{self.mouse.name}_opto_{self.reward}_isomap'
            save_name = 'isomap_binned_clusters_by_trials.npy'
        else:
            data_name_control = f'{self.mouse.name}_control_{self.reward}'
            data_name_opto = f'{self.mouse.name}_opto_{self.reward}'
            save_name = 'binned_clusters_by_trials.npy'

        clusters_control = self.clusters_by_days(data_name_control, control_lengths)
        clusters_opto = self.clusters_by_days(data_name_opto, opto_lengths)

        clusters_dict = {'control': clusters_control, 'opto': clusters_opto}
        np.save(join(self.week_data, 'manifold', save_name), clusters_dict)
