"""Prediction error MI with rewarded and prediction error trials matched on pupil size.

Run for the thirsty and then for the hungry day, on the mice with face
videos. The behaviour is the mean pupil size over MEASURE_SEC from the phase
onset; trials with MIN_PUPIL_FRAMES valid frames or fewer have no value. A
rewarded trial matches a prediction error trial whose pupil size is within
MATCH_TOLERANCE of it. Omission and surprise prediction errors are both used.
The rest is shared, in analyzer_pe_behavior.py. Part of
responses_types/pe_normalized_by_behavior.
"""
import numpy as np
from os.path import join

from core.config import *
from analysis.responses_types.pe_normalized_by_behavior.analyzer_pe_behavior import PENormalizedByBehavior, MEASURE_SEC, PUPIL_MICE, within_tolerance, run_mice

MIN_PUPIL_FRAMES = 5
PATH = join(RESULTS_PATH, 'responses_types', 'pe_normalized_to_behavior', 'pupil')


class PupilWater(PENormalizedByBehavior):
    """Matches rewarded and prediction error trials on the thirsty day by pupil size."""
    REWARD = 'water'
    NAME = 'pupil water'
    FILE_NAME = 'pupil_water'
    PATH = join(PATH, 'water')

    def load_behaviour(self):
        """The pupil size of every trial."""
        return np.load(join(self.day.data_dir_path, 'pupil_trials.npy'), allow_pickle=True)[()]['filtered_trials']

    def trial_measures(self, pupil, index, onsets):
        """Mean pupil size over MEASURE_SEC from the onset, None with too few valid frames."""
        window = MEASURE_SEC * self.sec_hz
        values = []
        for i, v in enumerate(index):
            trial = np.asarray(pupil[v][onsets[i]: onsets[i] + window])
            values.append(np.nanmean(trial) if np.sum(~np.isnan(trial)) > MIN_PUPIL_FRAMES else None)
        return values

    def is_match(self, reward_value, pe_value):
        """Pupil sizes within MATCH_TOLERANCE of each other."""
        return within_tolerance(reward_value, pe_value)


class PupilFood(PupilWater):
    """Matches rewarded and prediction error trials on the hungry day by pupil size."""
    REWARD = 'food'
    NAME = 'pupil food'
    FILE_NAME = 'pupil_food'
    PATH = join(PATH, 'food')


def main():
    """Run the pupil matching on the thirsty and then on the hungry day."""
    run_mice(PupilWater, PUPIL_MICE)
    run_mice(PupilFood, PUPIL_MICE)


if __name__ == '__main__':
    main()
