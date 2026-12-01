"""Analysis steps shared by the opto scripts: the recorded traces and the population vector."""
import numpy as np
import pandas as pd
from os import listdir
from os.path import join
from scipy.ndimage import uniform_filter1d
from sklearn.metrics.pairwise import cosine_similarity

from core.experiment_constants import ExperimentConstants

# Trials taken before the light starts and after it ends, shared by the scripts that
# compare the two windows
N_TRIALS_BEFORE = {'water': 7, 'food': 5}
N_TRIALS_AFTER = {'water': 14, 'food': 10}

MIN_NORMALIZER = 0.1  # the value the mice are normalized by is not taken below this

SEC_ZSCORE_BASELINE = 30  # the z score baseline stops this many seconds before the light
SEC_SMOOTHED_BASELINE = 60  # the smoothed baseline stops this many seconds before the light
SEC_SMOOTHING = 60  # seconds of the binned trace smoothed together


class OptoAnalyzer(ExperimentConstants):
    """The analysis the opto scripts share, built with the frame rate of the recording."""

    def __init__(self, sec_hz, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.sec_hz = sec_hz

    def load_day_data(self, day, opto_frames):
        """The sliding window dff of one day, every run after the other, normalized to its baseline."""
        data_dir = [join(day.data_dir_path, dir_path)
                    for dir_path in listdir(day.data_dir_path) if 'sw_dff' in dir_path][0]
        data_runs = [join(data_dir, file) for file in listdir(data_dir) if 'sw_dff' in file]
        all_runs_loaded = [pd.DataFrame(np.load(run_path)) for run_path in data_runs]
        concat_runs = pd.concat(all_runs_loaded, axis=1)
        concat_runs.columns = range(concat_runs.shape[1])
        return pd.DataFrame(self.zscore_normalization_by_baseline(concat_runs, opto_frames[0]))

    def zscore_normalization_by_baseline(self, data, opto_frame):
        """Every cell against its own activity before the light."""
        baseline = data.iloc[:, :opto_frame - self.sec_hz * SEC_ZSCORE_BASELINE]
        return data.sub(baseline.mean(axis=1), axis=0).div(baseline.std(axis=1), axis=0)

    def smooth_df_bl_sub(self, data, opto_frame):
        """The trace of every cell binned into seconds, smoothed and baseline subtracted."""
        num_groups = data.shape[1] // self.sec_hz
        reshaped_array = data.iloc[:, :num_groups * self.sec_hz].values.reshape(
            data.shape[0], num_groups, self.sec_hz)
        data_df = pd.DataFrame(np.mean(reshaped_array, axis=2),
                               columns=[f'Group_{i + 1}' for i in range(num_groups)])

        smoothed_arrays = []
        for i in range(len(data_df)):
            smoothed_array = uniform_filter1d(data_df.iloc[i], SEC_SMOOTHING)
            baseline = smoothed_array[:opto_frame - SEC_SMOOTHED_BASELINE].mean()
            smoothed_arrays.append(smoothed_array - baseline)

        return pd.DataFrame(smoothed_arrays)

    def find_light_trials(self, day, reward_index):
        """The trials of reward_index that were recorded while the light was on."""
        trials_type = day.load_data_dict()['trials_classification']
        light_onsets = np.where(trials_type == day.opto_trigger)[0]

        # A trigger turns the light on or off in turn, so it is on between every pair of them
        light_trials = []
        for i in range(0, len(light_onsets), 2):
            light_trials.extend([trial for trial in range(len(trials_type))
                                 if light_onsets[i] < trial < light_onsets[i + 1]])

        return [i for i, trial in enumerate(reward_index) if trial in light_trials]

    def calculate_population_vector(self, day, day_data, onsets, smoothing_window, n_bl, normalized):
        """The similarity of the population at every trial to how it looked before the light."""
        light_trials = self.find_light_trials(day, onsets)
        responses = pd.DataFrame([uniform_filter1d(day_data[cell], size=smoothing_window)
                                  for cell in range(len(day_data))])
        limit_bl = min(n_bl, light_trials[0])
        bl = responses.iloc[:, :limit_bl].mean(axis=1)
        similarities = [
            cosine_similarity(bl.to_numpy().reshape(1, -1), responses[trial].to_numpy().reshape(1, -1))[0][0]
            for trial in range(len(responses.iloc[0]))]

        if normalized:
            mean_bl = np.mean(similarities[:n_bl])
            return [value / mean_bl for value in similarities], light_trials
        return similarities, light_trials
