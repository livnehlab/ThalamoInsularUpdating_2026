"""Run, one recording run within a day.

Part of core/. Built by Day and by the scripts that need per-run flags or cues.
"""

import glob
from scipy import io
from os.path import join, basename

from .experiment_constants import ExperimentConstants
from .metadata import Metadata


class Run(ExperimentConstants):
    """A single run within a recording day.

    One continuous acquisition by the microscope, with the behavioural file saved
    alongside it and its own metadata flags. A day is made of several runs, and
    their frames are concatenated into one recording during processing.
    """

    def __init__(self, path, sec_hz, diff_water=False, negative_water_voltage=False, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.metadata = Metadata(path)
        self.diff_water = diff_water
        self.negative_water_voltage = negative_water_voltage
        self.name = basename(path)
        self.sec_hz = sec_hz
        self.path = path
        self._cues = None

    @property
    def cues(self):
        """The cue of every trial of this run, read on first use and kept after.

        Reading them means loading the run's MonkeyLogic file, which most callers
        never need, so it is left until something actually asks for them.
        """
        if self._cues is None:
            self._cues = self._find_cues()
        return self._cues

    def _find_cues(self):
        """The cue of every trial of this run, read from its MonkeyLogic file.

        Two layouts are handled: the newer file keeps the cues together in the
        TrialRecord entry, while the older one stores them one trial at a time
        under Trial1, Trial2 and so on.

        The index chains below carry no meaning of their own -- they are simply
        where MATLAB places the cues inside each layout.
        """
        mat_file = sorted(glob.glob(join(self.path, '**', '*.mat'), recursive=True))[0]
        mat_data = io.loadmat(mat_file)
        try:
            cues = mat_data['TrialRecord'][0][0][7][0]
        except KeyError:
            cues = [mat_data[f'Trial{i}'][0][0][4][0][0] for i in range(1, len(mat_data.keys()) - 5)][:-1]
        return cues

    # Metadata flags of the run
    @property
    def no_camera(self):
        """Whether the run is flagged as recorded without a camera."""
        return self.metadata.no_camera()

    @property
    def no_pellet_licks(self):
        """Whether the run is flagged as having no pellet lick signal."""
        return self.metadata.no_pellet_licks()

    @property
    def constant_pellet_licks(self):
        """Whether the run is flagged as having a constant pellet lick signal."""
        return self.metadata.constant_pellet_licks()

    @property
    def no_bb_down(self):
        """Whether the run is flagged as having no bb_down signal."""
        return self.metadata.no_bb_down()

    @property
    def roi_stuck_cap(self):
        """Whether the run carries the roi_stuck_cap flag."""
        return self.metadata.roi_stuck_cap()

    @property
    def no_increases(self):
        """Whether the run is flagged as having no increases, so they are rebuilt from the pellet position."""
        return self.metadata.no_increases()

    @property
    def use_pellet_x(self):
        """Whether the run is flagged to use the x position of the pellet."""
        return self.metadata.use_pellet_x()

    @property
    def ignore_roi(self):
        """Whether the run is flagged to ignore the ROI."""
        return self.metadata.ignore_roi()

    @property
    def manual_frames_count(self):
        """Whether the run is flagged to have its frames counted from the raw file size."""
        return self.metadata.manual_frames_count()
