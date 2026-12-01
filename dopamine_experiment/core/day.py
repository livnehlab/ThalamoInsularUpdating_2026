import re
import numpy as np
from os import listdir
from os.path import basename, join, dirname

from .processor import Processor


class Day(Processor):
    def __init__(self, path, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.path = path
        self.mouse_name = basename(dirname(path))
        self.name = basename(path)

    def load_data_dict(self):
        path = join(self.path, 'combined_data.npy')
        data = np.load(path, allow_pickle=True)[()]
        return data

    def run_paths(self):
        """Run folders for this day, sorted numerically by run number
        (run2 before run10) so that data processed per-run by different
        scripts (e.g. behavior vs. DLC pellet tracking) lines up trial-for-
        trial when later merged - not sorted lexicographically, which would
        put run10 before run2."""
        run_folders = [f for f in listdir(self.path) if 'run' in f]
        run_folders.sort(key=lambda f: int(re.search(r'\d+', f).group()))
        return [join(self.path, f) for f in run_folders]
