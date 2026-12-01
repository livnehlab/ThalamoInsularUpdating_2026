"""Prediction error MI with rewarded and prediction error trials matched on the lick rate.

The behaviour is the number of licks over MEASURE_SEC from the phase onset. A
rewarded trial matches a prediction error trial with the same number of
licks. Thirsty day, omission and surprise prediction errors. The rest is
shared, in analyzer_pe_behavior.py. Part of
responses_types/pe_normalized_by_behavior.
"""
from os.path import join

from core.config import *
from analysis.responses_types.pe_normalized_by_behavior.analyzer_pe_behavior import PENormalizedByBehavior, MEASURE_SEC, lick_onsets, run_mice

PATH = join(RESULTS_PATH, 'responses_types', 'pe_normalized_to_behavior', 'lick_rate')


class LickRate(PENormalizedByBehavior):
    """Matches rewarded and prediction error trials on the number of licks."""
    REWARD = 'water'
    NAME = 'lick rate'
    FILE_NAME = 'lick_rate'
    PATH = PATH

    def load_behaviour(self):
        """The water licks of every trial."""
        return self.day.load_data_dict()['water_licks']

    def trial_measures(self, licks, index, onsets):
        """Number of licks over MEASURE_SEC from the onset."""
        window = MEASURE_SEC * self.sec_hz
        return [len(lick_onsets(licks[v][onsets[i]: onsets[i] + window])) for i, v in enumerate(index)]

    def is_match(self, reward_value, pe_value):
        """Same number of licks."""
        return reward_value - 1 < pe_value < reward_value + 1


def main():
    """Run the lick rate matching on every mouse of the cell types experiment."""
    run_mice(LickRate, CELL_TYPES_MICE)


if __name__ == '__main__':
    main()
