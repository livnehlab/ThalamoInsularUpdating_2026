"""Day, one recording day of one mouse.

Part of core/. Mouse builds one Day per day folder, and Week reuses it for the
folder grouping the days of a week.
"""

import xmltodict
import numpy as np
from os import listdir
from os.path import basename, join, getsize, isdir, dirname

from .metadata import Metadata
from .experiment_constants import ExperimentConstants, CUES_LIGHT, CUES_REGULAR
from .main_analyzer import MainAnalyzer
from .run import Run

DATA_DICT_NAME = 'combined_data.npy'
BYTES_PER_PIXEL = 2  # the raw images are 16-bit


class Day(ExperimentConstants):
    """A single recording day of one mouse.

    Wraps the day folder on disk, which holds two kinds of subfolder:

        run1, run2, ...     Raw microscope output. Each carries an Experiment.xml
                            describing how the run was acquired, and the raw image
                            file itself.
        ...data...          Processed output: the suite2p folder, one subfolder per
                            run holding that run's inputs dictionary, and the
                            combined data dictionary of the whole day.

    The metadata flags of the session are read from the data folder, and decide
    which cue codes apply and how the frames should be counted.
    """

    def __init__(self, mouse_dict, path, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.path = path
        self.data_dir_path = self.find_in_dir(self.path, 'data')
        self.metadata = Metadata(self.data_dir_path)
        self.declare_cues()

        self.mouse_name = basename(dirname(path))
        self.name = basename(path)
        self.data_dict_name = DATA_DICT_NAME

        runs_paths = [join(self.data_dir_path, file) for file in sorted(listdir(self.data_dir_path))
                      if 'run' in file]
        self.runs_paths = [run_path for run_path in runs_paths if isdir(run_path)]
        self.raw_run_paths = [join(self.path, file) for file in sorted(listdir(self.path)) if 'run' in file]
        self.sec_hz = self.find_sec_hz()

        self.main_analyzer = MainAnalyzer(self.sec_hz)

    @staticmethod
    def find_in_dir(directory, name_part):
        """Full path of the entry of directory whose name contains name_part."""
        return [join(directory, file) for file in sorted(listdir(directory)) if name_part in file][0]

    # Metadata flags of the session
    @property
    def is_double(self):
        """Whether the session is flagged as double frames, which halves its frame rate and frame counts."""
        return self.metadata.is_double_frames()

    @property
    def is_light(self):
        """Whether the session is flagged as a light session, which uses the light cue codes."""
        return self.metadata.is_light()

    @property
    def is_water_ai14(self):
        """Whether the session is flagged as recording the water signal on input ai14."""
        return self.metadata.is_water_ai14()

    @property
    def negative_water_voltage(self):
        """Whether the session is flagged as having a negative water voltage."""
        return self.metadata.negative_water_voltage()

    def suite2p_path(self):
        """Path of the suite2p output folder of this day."""
        return join(self.find_in_dir(self.data_dir_path, 'suite2p'), 'plane0')

    def combined_data_dict_path(self):
        """Path of the combined data dictionary of this day."""
        return self.find_in_dir(self.data_dir_path, self.data_dict_name)

    def declare_cues(self):
        """Set the cue codes of this day, which differ between light and regular sessions."""
        if self.is_light:
            self.pellet_signal = CUES_LIGHT['PELLET_SIGNAL']
            self.fluid_signal = CUES_LIGHT['FLUID_SIGNAL']
            self.neutral_signal = CUES_LIGHT['NEUTRAL_SIGNAL']
            self.omission_fluid_signal = CUES_LIGHT['OMISSION_FLUID_SIGNAL']
            self.omission_pellet_signal = CUES_LIGHT['OMISSION_PELLET_SIGNAL']
            self.opto_trigger_signal = CUES_LIGHT['OPTO_TRIGGER']
            self.fluid_light_signal = CUES_LIGHT['FLUID_LIGHT_SIGNAL']
            self.neutral_light_signal = CUES_LIGHT['NEUTRAL_LIGHT_SIGNAL']
            self.neutral_light_omission_signal = CUES_LIGHT['NEUTRAL_LIGHT_OMISSION_SIGNAL']
            self.neutral_light_off_signal = CUES_LIGHT['NEUTRAL_LIGHT_OFF_SIGNAL']
            self.pellet_light_signal = CUES_LIGHT['PELLET_LIGHT_SIGNAL']
            self.pellet_light_O_signal = CUES_LIGHT['PELLET_LIGHT_O_SIGNAL']
            self.pellet_light_off_signal = CUES_LIGHT['PELLET_LIGHT_OFF']
        else:
            self.pellet_signal = CUES_REGULAR['PELLET_SIGNAL']
            self.fluid_signal = CUES_REGULAR['FLUID_SIGNAL']
            self.omission_fluid_signal = CUES_REGULAR['OMISSION_FLUID_SIGNAL']
            self.omission_pellet_signal = CUES_REGULAR['OMISSION_PELLET_SIGNAL']
            self.neutral_signal = CUES_REGULAR['NEUTRAL_SIGNAL']
            self.surprise_fluid_signal = CUES_REGULAR['SURPRISE_FLUID_SIGNAL']
            self.surprise_pellet_signal = CUES_REGULAR['SURPRISE_PELLET_SIGNAL']

    def find_sec_hz(self):
        """Frame rate of the recording, in Hz.

        Read from the microscope's Experiment.xml, and halved on double-frame
        sessions. Falls back to the suite2p ops for a week folder, which has no
        raw runs.
        """
        try:
            xml_path = self.find_in_dir(self.raw_run_paths[0], 'Experiment')
            with open(xml_path, 'r', encoding='utf-8') as file:
                xml_output = file.read()
            xml_data = xmltodict.parse(xml_output)['ThorImageExperiment']
            frame_rate = round(float(xml_data['LSM']['@frameRate']))
            if self.is_double:
                frame_rate = round(frame_rate / 2)
            return frame_rate
        except IndexError:
            ops_path = join(self.suite2p_path(), 'ops.npy')
            return np.load(ops_path, allow_pickle=True)[()]['fs']

    def load_inputs_dict_per_run(self):
        """Load the inputs dictionary of every run, and return it with its paths.

        One dictionary per run, holding that run's behavioural information. Its
        keys include 'cues', 'trials_classification', 'increases', 'licks_pellet',
        'pellet_y', 'bb_up' and 'trials_onsets'.
        """
        run_dict_paths = [self.find_in_dir(run_path, 'inputs_dict') for run_path in self.runs_paths]
        loaded_dicts = [np.load(run_dict, allow_pickle=True)[()] for run_dict in run_dict_paths]

        return loaded_dicts, run_dict_paths

    def load_data_dict(self):
        """Load the combined data dictionary of this day.

        Holds the full cell data together with the behavioural information, for
        the whole day rather than run by run.
        """
        data_path = self.combined_data_dict_path()
        return np.load(data_path, allow_pickle=True).tolist()

    def find_frames_per_run(self):
        """Frame index at which each run ends within the concatenated recording.

        The first entry is 0, so consecutive entries bound one run. A run that was
        stopped early, or flagged for a manual count, is measured from the size of
        its raw image file instead of from the planned number of timepoints.
        """
        manual_count = [Run(path, self.sec_hz).manual_frames_count for path in self.runs_paths]
        frames_per_run = [0]
        for i_path, path in enumerate(self.raw_run_paths):
            xml_path = join(path, 'Experiment.xml')
            with open(xml_path, 'r', encoding='utf-8') as file:
                xml_output = file.read()
            xml_data = xmltodict.parse(xml_output)['ThorImageExperiment']

            if xml_data['ExperimentStatus']['@value'] == 'Stopped' or manual_count[i_path]:
                raw_file = join(path, 'Image_001_001.raw')
                pixels_x = int(xml_data['LSM']['@pixelX'])
                pixels_y = int(xml_data['LSM']['@pixelY'])
                frames = int(getsize(raw_file) / pixels_x / pixels_y / BYTES_PER_PIXEL)
                frames_per_run.append(frames)
            else:
                frames_per_run.append(int(xml_data['Timelapse']['@timepoints']))

        if self.is_double:
            frames_per_run = [round(run / 2) for run in frames_per_run]

        runs_indexes = [sum(frames_per_run[:i + 1]) for i in range(len(frames_per_run))]
        return runs_indexes

    def load_suite2p_output(self, file_types):
        """Load the requested files from the suite2p folder of this day.

        file_types are the file names to read, for example
        ('stat.npy', 'iscell_final.npy', 'ops.npy') for the ROI statistics, the
        cell classification and the recording settings. They are returned in the
        order given.
        """
        suite2p_dir_path = self.suite2p_path()
        files_to_load = [join(suite2p_dir_path, file) for file in file_types]
        return [np.load(path, allow_pickle=True) for path in files_to_load]
