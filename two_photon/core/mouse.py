"""Mouse, one mouse with its recording days.

Part of core/. Scripts build one per mouse from a config.py entry and the days
and week of one experiment.
"""

from os import listdir
from os.path import basename, join

from .day import Day
from .week import Week


class Mouse:
    """A single mouse: its recording days, and optionally the week holding them.

    mouse_dict is one of the mouse entries defined in config.py. days is the
    tuple of day folder names for the experiment being analysed, and week the
    name of the week folder they belong to.

    All days of a mouse are recorded at the same frame rate, so sec_hz is taken
    from the first one.
    """

    def __init__(self, mouse_dict, days, week=None, location=None):
        self.path = mouse_dict['path']
        self.name = basename(mouse_dict['path'])
        self.days_paths = self.find_days(days)
        self.days = [Day(mouse_dict, day_path) for day_path in self.days_paths]
        self.sec_hz = self.days[0].sec_hz
        self.week = Week(mouse_dict, week, self.days) if week else None
        self.location = location

    def find_days(self, days_list):
        """Return the full path of every day folder, ordered as in days_list."""
        all_files = listdir(self.path)
        missing_days = [day for day in days_list if day not in all_files]
        if missing_days:
            raise FileNotFoundError(
                f'{self.name}: day folders missing from {self.path}: {missing_days}')
        return [join(self.path, day) for day in days_list]
