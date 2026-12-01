import re
import json
import numpy as np
from os import listdir
from os.path import join, isdir

from .configurations import BASE_PATH


class Day:

    def __init__(self, mouse_name, day_name):
        self.mouse_name = mouse_name
        self.name = day_name
        self.path = join(BASE_PATH, mouse_name, day_name)

    def day_data_path(self):
        return join(self.path, f'{self.mouse_name}_{self.name}_day_data.json')

    def day_data(self):
        """
        Load this day's trial-aligned data from its JSON file.

        Returns a dict where most fields (e.g. 'cues', 'trials_type') are
        single numpy arrays, and per-trial signal fields (e.g. 'licks_water',
        'licks_food', 'bb_up', 'bb_down', 'led') are lists of numpy arrays,
        one array per trial. The distinction is inferred from the JSON shape:
        a list of lists is restored as a list of arrays, everything else as
        a single array.
        """
        path = self.day_data_path()
        with open(path, 'r') as f:
            raw = json.load(f)
        data = {}
        for key, val in raw.items():
            if isinstance(val, list) and val and isinstance(val[0], list):
                data[key] = [np.array(a) for a in val]  # restore as list of arrays
            else:
                data[key] = np.array(val)
        return data

    def run_paths(self):
        """Run folders for this day, sorted numerically by run number (run2 before run10), so that
        every preprocessing script handles the runs in the same order."""
        run_folders = [p for p in listdir(self.path) if "run" in p and isdir(join(self.path, p))]
        run_folders.sort(key=lambda p: int(re.search(r'\d+', p).group()))
        return [join(self.path, p) for p in run_folders]
