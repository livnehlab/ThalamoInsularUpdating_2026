"""Week, the folder grouping the recording days of one mouse.

Part of core/. Mouse builds one when it is given a week folder.
"""

from os.path import join

from .day import Day


class Week(Day):
    """The week folder grouping several recording days of one mouse.

    A week is organised on disk like a day -- same folder layout, same combined
    data files -- so it reuses Day.
    """

    def __init__(self, mouse_dict, week_name, *args, **kwargs):
        self.path = join(mouse_dict['path'], week_name)
        super().__init__(mouse_dict, self.path, *args, **kwargs)