"""Omission prediction error MI with rewarded and omission trials matched on anticipatory licking.

The behaviour is the number of licks during the cue, before the outcome is
known. A rewarded trial matches an omission trial with the same number of
anticipatory licks. Omission trials with fewer than two anticipatory licks are
not used.
The rest is shared, in analyzer_pe_behavior.py. Part of
responses_types/pe_normalized_by_behavior.
"""
from os.path import join

from core.config import *
from analysis.responses_types.pe_normalized_by_behavior.analyzer_pe_behavior import PENormalizedByBehavior, lick_onsets, run_mice

PATH = join(RESULTS_PATH, 'responses_types', 'pe_normalized_to_behavior', 'anticipatory_licks')


class AnticipatoryLicking(PENormalizedByBehavior):
    """Matches rewarded and omission trials on the number of licks during the cue."""
    REWARD = 'water'
    PE_TYPES = ['omission']
    NAME = 'anticipatory licks'
    FILE_NAME = 'anticipatory_licks'
    PATH = PATH

    def load_behaviour(self):
        """The water licks of every trial."""
        return self.day.load_data_dict()['water_licks']

    def trial_measures(self, licks, index, onsets):
        """Number of licks during the cue in each trial; the same for every phase."""
        start = self.sec_hz * self.sec_pre_trial
        end = self.sec_hz * (self.sec_pre_trial + self.cue_duration)
        return [len(lick_onsets(licks[i][start:end])) for i in index]

    def is_match(self, reward_value, pe_value):
        """Same number of anticipatory licks, omission trials with fewer than two left out."""
        return pe_value != 0 and max(1, pe_value - 1) < reward_value < pe_value + 1


def main():
    """Run the anticipatory licking matching on every mouse of the cell types experiment."""
    run_mice(AnticipatoryLicking, CELL_TYPES_MICE)


if __name__ == '__main__':
    main()
