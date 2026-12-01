import numpy as np

from .processor import Processor


class MainAnalyzer(Processor):

    def __init__(self, *args, **kwargs):
        Processor.__init__(self, *args, **kwargs)
        self.frames_pre_trial = int(self.sec_hz * self.sec_pre_trial)
        self.cue_frames = int(self.sec_hz * self.cue_duration)

    def min_max_trace(self, cell_data):
        cell_activity = np.hstack(cell_data)
        max_percentage_value = np.percentile(cell_activity, 99)
        min_percentage_value = np.percentile(cell_activity, 1)
        normalized_cell_activity = [(trial - min_percentage_value) / (max_percentage_value - min_percentage_value)
                                    for trial in cell_data]
        return normalized_cell_activity
