"""Metadata, the flags describing how a session was recorded.

Part of core/. Day and Run each build one from their folder and forward the
flags they need as their own properties.
"""

from os import listdir


class Metadata:
    """The flags describing how a session was recorded.

    Flags are marker entries inside the session folder whose name starts with an
    underscore, so a folder named '_nocamera' raises the NO_CAMERA flag. The
    underscore is stripped and the name lowercased, which means the values listed
    in Flags have to match the marker names on disk exactly.

    Only markers matching a flag below are ever read: a misspelled marker is kept
    but no accessor will find it.
    """

    class Flags:

        LIGHT_DAY = 'light'
        DOUBLE_FRAMES = 'double'
        NO_CAMERA = 'nocamera'
        WATER_AI14 = 'waterai14'
        NEGATIVE_WATER_VOLTAGE = 'vwnegative'
        NO_PELLET_LICKS = 'nopelletlicks'
        CONSTANT_PELLET_LICKS = 'constantpelletlicks'
        NO_BB_DOWN = 'nobbdown'
        ROI_STUCK_CAP = 'roistuckcap'
        NO_INCREASES = 'noincreases'
        USE_PELLET_X = 'usepelletx'
        IGNORE_ROI = 'ignoreroi'
        MANUAL_FRAMES = 'manualframescount'

    def __init__(self, folder_path):
        self._meta_props = {file.lower().strip('_') for file in listdir(folder_path) if file.startswith('_')}

    def has_flag(self, flag): return flag in self._meta_props

    def is_light(self): return self.has_flag(self.Flags.LIGHT_DAY)

    def is_double_frames(self): return self.has_flag(self.Flags.DOUBLE_FRAMES)

    def no_camera(self): return self.has_flag(self.Flags.NO_CAMERA)

    def is_water_ai14(self): return self.has_flag(self.Flags.WATER_AI14)

    def negative_water_voltage(self): return self.has_flag(self.Flags.NEGATIVE_WATER_VOLTAGE)

    def no_pellet_licks(self): return self.has_flag(self.Flags.NO_PELLET_LICKS)

    def constant_pellet_licks(self): return self.has_flag(self.Flags.CONSTANT_PELLET_LICKS)

    def no_bb_down(self): return self.has_flag(self.Flags.NO_BB_DOWN)

    def roi_stuck_cap(self): return self.has_flag(self.Flags.ROI_STUCK_CAP)

    def no_increases(self): return self.has_flag(self.Flags.NO_INCREASES)

    def use_pellet_x(self): return self.has_flag(self.Flags.USE_PELLET_X)

    def ignore_roi(self): return self.has_flag(self.Flags.IGNORE_ROI)

    def manual_frames_count(self): return self.has_flag(self.Flags.MANUAL_FRAMES)
