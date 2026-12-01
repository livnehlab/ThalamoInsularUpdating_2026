"""Surprise prediction error MI with rewarded and surprise trials matched on chewing.

The behaviour is the mean chewing movement over MEASURE_SEC from the phase
onset. A rewarded trial matches a surprise trial whose chewing is within
MATCH_TOLERANCE of it. Hungry day, surprise prediction errors only. The rest
is shared, in analyzer_pe_behavior.py. Part of
responses_types/pe_normalized_by_behavior.
"""
import numpy as np
from os.path import join

from core.config import *
from analysis.responses_types.pe_normalized_by_behavior.analyzer_pe_behavior import PENormalizedByBehavior, MEASURE_SEC, within_tolerance, run_mice

PATH = join(RESULTS_PATH, 'responses_types', 'pe_normalized_to_behavior', 'chewing')


class Chewing(PENormalizedByBehavior):
    """Matches rewarded and surprise trials on the amount of chewing."""
    REWARD = 'food'
    PE_TYPES = ['surprise']
    NAME = 'chewing'
    FILE_NAME = 'chewing'
    PATH = PATH

    def load_behaviour(self):
        """The chewing movement of every trial."""
        return self.day.main_analyzer.find_movement_trials(self.day)

    def trial_measures(self, chewings, index, onsets):
        """Mean chewing over MEASURE_SEC from the onset."""
        window = MEASURE_SEC * self.sec_hz
        return [np.mean(chewings[v][onsets[i]: onsets[i] + window]) for i, v in enumerate(index)]

    def is_match(self, reward_value, pe_value):
        """Chewing within MATCH_TOLERANCE of each other."""
        return within_tolerance(reward_value, pe_value)


def main():
    """Run the chewing matching on every mouse of the cell types experiment."""
    run_mice(Chewing, CELL_TYPES_MICE)


if __name__ == '__main__':
    main()
