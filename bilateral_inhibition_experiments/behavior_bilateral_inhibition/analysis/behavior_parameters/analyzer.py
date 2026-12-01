import numpy as np
from core.configurations import *


class Analyzer:
    """Shared base logic for the behavior_parameters scripts: selecting
    comparable control/opto trial windows for a day."""

    def __init__(self, frame_rate):
        self.frame_rate = frame_rate

    def find_last_drank_and_water_trials(self, day_data):
        """Return all water trials' licks, the index of the last trial with
        meaningful drinking (>1 lick after the 4s mark), and the water
        trial indices. Assumes every day has at least one such trial."""
        water_index = np.where(day_data['cues'] == WATER_SIGNAL)[0]
        licks_water = [day_data['licks_water'][t] for t in water_index]
        last_drank = [i for i, trial in enumerate(licks_water) if sum(trial[self.frame_rate * 4:]) > 1][-1]
        return licks_water, last_drank, water_index

    def select_windows_by_control(self, day):
        """Select comparable control-period and opto-period trial windows
        for this day.

        n_start is the index of the last control-period water trial (the
        trial right before the LED/opto period begins). The test window is
        [last_drank - n_test, last_drank]: the trials leading up to the last
        drank trial, sized to a quarter of the full opto period but capped
        at n_start, so it can't be larger than the available control window.

        Returns (n_start, [test_window_start, test_window_end]).
        """
        day_data = day.day_data()
        licks_water, last_drank, water_index = self.find_last_drank_and_water_trials(day_data)
        n_start = [i for i, t in enumerate(water_index) if sum(day_data['led'][t]) > 0][0] - 1
        total_light_period = last_drank - n_start
        n_test = min(int(total_light_period / 4), n_start)
        return n_start, [last_drank - n_test, last_drank]