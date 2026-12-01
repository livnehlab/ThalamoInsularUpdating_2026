"""Prediction error MI with rewarded and prediction error trials matched on the licking rhythm.

The behaviour is the SD of the intervals between lick onsets over MEASURE_SEC
from the phase onset; trials with fewer than three licks have no value. A
rewarded trial matches a prediction error trial whose SD is within
MATCH_TOLERANCE of it. Thirsty day, omission and surprise prediction errors.
The rest is shared, in analyzer_pe_behavior.py. Part of
responses_types/pe_normalized_by_behavior.
"""
import numpy as np
from os.path import join

from core.config import *
from analysis.responses_types.pe_normalized_by_behavior.analyzer_pe_behavior import PENormalizedByBehavior, MEASURE_SEC, lick_onsets, within_tolerance, run_mice

PATH = join(RESULTS_PATH, 'responses_types', 'pe_normalized_to_behavior', 'bouts')


class LickBouts(PENormalizedByBehavior):
    """Matches rewarded and prediction error trials on the regularity of licking."""
    REWARD = 'water'
    NAME = 'bouts'
    FILE_NAME = 'bouts'
    PATH = PATH

    def load_behaviour(self):
        """The water licks of every trial."""
        return self.day.load_data_dict()['water_licks']

    def trial_measures(self, licks, index, onsets):
        """SD of the intervals between lick onsets over MEASURE_SEC from the onset, None with fewer than 3 licks."""
        window = MEASURE_SEC * self.sec_hz
        values = []
        for i, v in enumerate(index):
            gaps = np.diff(lick_onsets(licks[v][onsets[i]: onsets[i] + window]))
            values.append(np.std(gaps) if len(gaps) >= 2 else None)
        return values

    def is_match(self, reward_value, pe_value):
        """Interval SDs within MATCH_TOLERANCE of each other."""
        return within_tolerance(reward_value, pe_value)


def main():
    """Run the licking rhythm matching on every mouse of the cell types experiment."""
    run_mice(LickBouts, CELL_TYPES_MICE)


if __name__ == '__main__':
    main()
