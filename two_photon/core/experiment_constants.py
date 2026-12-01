"""Codes and parameters shared across the pipeline.

Two kinds of number are defined here. The cue codes below are what the
behavioural rig emits during a session, and differ between regular and light
sessions. The trial classification codes inside ExperimentConstants are what the
analysis assigns to each trial afterwards.
"""

CUES_REGULAR = {
    'PELLET_SIGNAL': 1,
    'FLUID_SIGNAL': 2,
    'NEUTRAL_SIGNAL': 5,
    'OMISSION_FLUID_SIGNAL': 9,
    'OMISSION_PELLET_SIGNAL': 8,
    'SURPRISE_FLUID_SIGNAL': 10,
    'SURPRISE_PELLET_SIGNAL': 11
}

CUES_LIGHT = {
    'PELLET_SIGNAL': 1,
    'FLUID_SIGNAL': 2,
    'NEUTRAL_SIGNAL': 3,
    'OPTO_TRIGGER': 4,
    'OMISSION_PELLET_SIGNAL': 5,
    'OMISSION_FLUID_SIGNAL': 6,
    'FLUID_LIGHT_SIGNAL': 7,
    'NEUTRAL_LIGHT_SIGNAL': 8,
    'NEUTRAL_LIGHT_OMISSION_SIGNAL': 9,
    'PELLET_LIGHT_SIGNAL': 10,
    'PELLET_LIGHT_O_SIGNAL': 11,
    'PELLET_LIGHT_OFF': 12,
    'NEUTRAL_LIGHT_OFF_SIGNAL': 13
}


class ExperimentConstants(object):
    """Codes and parameters shared by every object in the pipeline.

    Day, Week, Run, MainAnalyzer and Visualizer all inherit from this class, so
    they classify trials with the same numeric codes and analyse them with the
    same timing parameters. Only the frame rate is passed in, since it is read off
    each recording.

    The cue signal attributes are declared here as None and filled in by
    Day.declare_cues(), which picks the codes matching the type of the session.
    A light session and a regular session use different cues, so only the
    relevant attributes are set.
    """

    # Trial classification codes -- regular (no light) sessions
    DRANK = 1
    NOT_DRANK = 2
    ATE = 3
    NOT_ATE = 4
    NEUTRAL = 5
    OMISSION_WATER = 6
    OMISSION_PELLET = 7
    OMISSION_FOOD_TASTE = 8
    PROBLEM = 9
    SURPRISE_FLUID = 10
    SURPRISE_PELLET = 11

    # Trial classification codes -- opto sessions, light on
    DRANK_LIGHT = 14
    NOT_DRANK_LIGHT = 15
    NEUTRAL_LIGHT = 16
    ATE_LIGHT = 17
    NOT_ATE_LIGHT = 18
    OPTO_TRIGGER = 19  # marks a light onset or offset, not a trial outcome
    OMISSION_FLUID_LIGHT = 20
    OMISSION_PELLET_LIGHT = 21

    # Trial classification codes -- opto sessions, between two light pulses
    DRANK_BETWEEN_LIGHT = 22
    OMISSION_FLUID_BETWEEN_LIGHT = 23
    ATE_BETWEEN_LIGHT = 24
    OMISSION_PELLET_BETWEEN_LIGHT = 25
    NEUTRAL_BETWEEN_LIGHT = 26
    NOT_DRANK_BETWEEN_LIGHT = 27
    NOT_ATE_BETWEEN_LIGHT = 28

    NOT_ATE_LICKED = 29

    # General configurations
    SEC_PRE_TRIAL = 2  # seconds of baseline kept before the cue
    CUE_DURATION = 2  # seconds
    SEC_HZ = None  # frame rate, taken from the recording

    # Sliding window dff configurations
    SEC_DFF = 240  # length of the sliding window, in seconds

    def __init__(self, sec_hz=SEC_HZ):
        # Cue codes, filled in by Day.declare_cues()
        self.pellet_signal = None
        self.fluid_signal = None
        self.omission_fluid_signal = None
        self.omission_pellet_signal = None
        self.neutral_signal = None
        self.neutral_light_off_signal = None
        self.surprise_fluid_signal = None
        self.surprise_pellet_signal = None
        self.opto_trigger_signal = None
        self.fluid_light_signal = None
        self.neutral_light_signal = None
        self.neutral_light_omission_signal = None
        self.pellet_light_signal = None
        self.pellet_light_O_signal = None  # O for omission, but still a food trial
        self.pellet_light_off_signal = None

        self.drank = self.DRANK
        self.not_drank = self.NOT_DRANK
        self.ate = self.ATE
        self.not_ate = self.NOT_ATE
        self.neutral = self.NEUTRAL
        self.omission_water = self.OMISSION_WATER
        self.omission_pellet = self.OMISSION_PELLET
        self.omission_food_taste = self.OMISSION_FOOD_TASTE
        self.problem = self.PROBLEM
        self.surprise_fluid = self.SURPRISE_FLUID
        self.surprise_pellet = self.SURPRISE_PELLET
        self.drank_light = self.DRANK_LIGHT
        self.drank_between_light = self.DRANK_BETWEEN_LIGHT
        self.not_drank_light = self.NOT_DRANK_LIGHT
        self.not_drank_between_light = self.NOT_DRANK_BETWEEN_LIGHT
        self.omission_fluid_light = self.OMISSION_FLUID_LIGHT
        self.omission_fluid_between_light = self.OMISSION_FLUID_BETWEEN_LIGHT
        self.neutral_light = self.NEUTRAL_LIGHT
        self.neutral_between_light = self.NEUTRAL_BETWEEN_LIGHT
        self.ate_light = self.ATE_LIGHT
        self.ate_between_light = self.ATE_BETWEEN_LIGHT
        self.not_ate_light = self.NOT_ATE_LIGHT
        self.not_ate_between_light = self.NOT_ATE_BETWEEN_LIGHT
        self.omission_pellet_light = self.OMISSION_PELLET_LIGHT
        self.omission_pellet_between_light = self.OMISSION_PELLET_BETWEEN_LIGHT
        self.opto_trigger = self.OPTO_TRIGGER
        self.not_ate_licked = self.NOT_ATE_LICKED

        self.sec_hz = sec_hz
        self.sec_pre_trial = self.SEC_PRE_TRIAL
        self.cue_duration = self.CUE_DURATION

        self.sec_dff = self.SEC_DFF
