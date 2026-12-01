class Processor(object):

    # raw cue signals (from MonkeyLogic)
    PELLET_SIGNAL = 1
    FLUID_SIGNAL = 2
    NEUTRAL_SIGNAL = 3
    PELLET_OMISS_SIGNAL = 4
    FLUID_OMISS_SIGNAL = 5
    FLUID_SURPRISE_SIGNAL = 12
    PELLET_SURPRISE_SIGNAL = 13

    # trials_classification
    DRANK = 1
    NOT_DRANK = 2
    ATE = 3
    NOT_ATE = 4
    NEUTRAL = 5
    PROBLEM = 6
    OMISSION_WATER = 7
    OMISSION_PELLET = 8
    SURPRISE_FLUID_DRANK = 9
    SURPRISE_FLUID_NOT_DRANK = 10
    SURPRISE_PELLET_ATE = 11
    SURPRISE_PELLET_NOT_ATE = 12

    # general configurations
    SEC_HZ = 50
    CUE_DURATION = 2
    SEC_PRE_TRIAL = 2

    def __init__(
        self,
        pellet_signal=PELLET_SIGNAL,
        fluid_signal=FLUID_SIGNAL,
        neutral_signal=NEUTRAL_SIGNAL,
        pellet_omiss_signal=PELLET_OMISS_SIGNAL,
        fluid_omiss_signal=FLUID_OMISS_SIGNAL,
        fluid_surprise_signal=FLUID_SURPRISE_SIGNAL,
        pellet_surprise_signal=PELLET_SURPRISE_SIGNAL,

        drank=DRANK,
        not_drank=NOT_DRANK,
        ate=ATE,
        not_ate=NOT_ATE,
        neutral=NEUTRAL,
        problem=PROBLEM,
        omission_water=OMISSION_WATER,
        omission_pellet=OMISSION_PELLET,
        surprise_fluid_drank=SURPRISE_FLUID_DRANK,
        surprise_fluid_not_drank=SURPRISE_FLUID_NOT_DRANK,
        surprise_pellet_ate=SURPRISE_PELLET_ATE,
        surprise_pellet_not_ate=SURPRISE_PELLET_NOT_ATE,

        sec_hz=SEC_HZ,
        sec_pre_trial=SEC_PRE_TRIAL,
        cue_duration=CUE_DURATION,
    ):
        self.pellet_signal = pellet_signal
        self.fluid_signal = fluid_signal
        self.neutral_signal = neutral_signal
        self.pellet_omiss_signal = pellet_omiss_signal
        self.fluid_omiss_signal = fluid_omiss_signal
        self.fluid_surprise_signal = fluid_surprise_signal
        self.pellet_surprise_signal = pellet_surprise_signal

        self.drank = drank
        self.not_drank = not_drank
        self.ate = ate
        self.not_ate = not_ate
        self.neutral = neutral
        self.problem = problem
        self.omission_water = omission_water
        self.omission_pellet = omission_pellet
        self.surprise_fluid_drank = surprise_fluid_drank
        self.surprise_fluid_not_drank = surprise_fluid_not_drank
        self.surprise_pellet_ate = surprise_pellet_ate
        self.surprise_pellet_not_ate = surprise_pellet_not_ate

        self.sec_hz = sec_hz
        self.sec_pre_trial = sec_pre_trial
        self.cue_duration = cue_duration
