"""Omission prediction error MI with rewarded and omission trials matched on the first lick time.

The behaviour is the time of the first lick after the cue onset. A rewarded
trial matches an omission trial whose first lick is less than
ONSET_TOLERANCE_FRAMES frames away; trials without a lick have no value.
Thirsty day, omission prediction errors only. The rest is shared, in
analyzer_pe_behavior.py. Part of responses_types/pe_normalized_by_behavior.
"""
import numpy as np
from os.path import join

from core.config import *
from analysis.responses_types.pe_normalized_by_behavior.analyzer_pe_behavior import PENormalizedByBehavior, run_mice

ONSET_TOLERANCE_FRAMES = 3
PATH = join(RESULTS_PATH, 'responses_types', 'pe_normalized_to_behavior', 'lick_onset')


class LickOnset(PENormalizedByBehavior):
    """Matches rewarded and omission trials on when the mouse starts licking."""
    REWARD = 'water'
    PE_TYPES = ['omission']
    NAME = 'lick onset'
    FILE_NAME = 'lick_onset'
    PATH = PATH

    def load_behaviour(self):
        """The water licks of every trial."""
        return self.day.load_data_dict()['water_licks']

    def trial_measures(self, licks, index, onsets):
        """Frame of the first lick after the cue onset, None without licks; the same for every phase."""
        values = []
        for i in index:
            trial_licks = np.where(np.array(licks[i][self.sec_hz * self.sec_pre_trial:]) > 0)[0]
            values.append(trial_licks[0] if len(trial_licks) else None)
        return values

    def is_match(self, reward_value, pe_value):
        """First licks less than ONSET_TOLERANCE_FRAMES frames apart."""
        return reward_value - ONSET_TOLERANCE_FRAMES < pe_value < reward_value + ONSET_TOLERANCE_FRAMES


def main():
    """Run the first lick matching on every mouse of the cell types experiment."""
    run_mice(LickOnset, CELL_TYPES_MICE)


if __name__ == '__main__':
    main()
