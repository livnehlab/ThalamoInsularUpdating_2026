"""Give every trial of a day the type describing what the mouse did in it.

The cue says what the trial offered, and the beam breaks, the licks and the
pellet trace say what happened afterwards. The two are combined here into one
code per trial, saved back into the inputs dictionary of the run as
trials_classification, and drawn into the figures folder of the day.

On a light session the cues are first turned into their regular equivalents, the
trials are classified as if the session held no light at all, and the light state
is put back afterwards. Both of those steps belong to MainAnalyzer.

Third step of the behaviour pipeline: runs on the dictionaries written by
process_sync_inputs.py and filled in by process_pellet_position.py.
"""
import numpy as np
from os.path import join

from core.config import *
from core.run import Run
from core.mouse import Mouse
from core.experiment_constants import ExperimentConstants
from analysis.pre_processing.behavior.behavior_visualizer import BehaviorVisualizer
from analysis.pre_processing.behavior.behavior_analyzer import find_increases

MICE = ALL_MICE

# How long the pellet takes to travel between the two beam breaks. A pellet
# reaching the lower one sooner than the minimum, or later than the maximum, did
# not simply fall through the gate
MAX_BB_INTERVAL_FACTOR = 16
MIN_BB_INTERVAL_FACTOR = 13

# The pellet only counts as raised when it is within this distance of the highest
# point it reached in the run. Deliberately wider than the margin used to find the
# increases in process_pellet_position.py
PELLET_RAISED_MARGIN = 150

# A pellet seen for less than this never arrived to the mouse, it fell off the cap
SEC_MIN_PELLET_VISIBLE = 1 / 3

# A pellet still in view this close to the end of the trial never reached the mouse
SEC_TRIAL_END = 2

# The pellet has to be in view for this long to count as having sat in the cap
SEC_PELLET_IN_CAP = 2

# A rise this soon after the pellet first appears is the trace starting after a
# gap rather than the mouse reaching for it
SEC_TRACE_START_GAP = 1 / 6

# Slack around the lower beam break, for telling a movement of the mouse apart
# from the gate carrying the pellet down
SEC_BB_DOWN_MARGIN = 1

# The pellet leaving the view this long before the lower beam break means the
# mouse took it rather than it falling through
SEC_PELLET_TAKEN_BEFORE_BB_DOWN = 3

# The beam breaks are only trusted to mark a problem once the pellet trace has
# been cleaned, so a trial holding more than this many low readings is a pellet
# stacked on top of another one rather than a pellet in the cap
MIN_STACKED_PELLET_FRAMES = 5

# A cap counted as occupied before the trial began. Runs whose ROI catches the
# cap itself need more than a few frames before it counts
MAX_STUCK_CAP_FRAMES = 10


class TrialsClassifier(ExperimentConstants):
    """The trial types of one day, read off its behavioural inputs."""

    def __init__(
            self, sec_hz, *args, max_bb_interval_factor=MAX_BB_INTERVAL_FACTOR,
            min_bb_interval_factor=MIN_BB_INTERVAL_FACTOR, **kwargs):
        super().__init__(*args, **kwargs)
        self.sec_hz = sec_hz
        self.max_bb_interval_factor = max_bb_interval_factor
        self.min_bb_interval_factor = min_bb_interval_factor

    @property
    def max_bb_interval(self):
        return self.sec_hz * self.max_bb_interval_factor

    @property
    def min_bb_interval(self):
        return self.sec_hz * self.min_bb_interval_factor

    @property
    def frames_pre_trial(self):
        return int(self.sec_hz * self.sec_pre_trial)

    @property
    def cue_duration_frames(self):
        return int(self.sec_hz * self.cue_duration)

    def classify_run(self, data_dict, day, run):
        """The trial types of one run, light sessions included.

        A light session is classified against its regular equivalents and the
        light state is put back afterwards, so that the same rules decide what
        the mouse did whether the light was on or off.
        """
        cues = data_dict['cues']

        if not day.is_light:
            return self.classify_trials(data_dict, day, run, cues)

        regular_cues = day.main_analyzer.change_to_regular_opto_cues(day, cues)
        regular_trials = self.classify_trials(data_dict, day, run, regular_cues)
        return day.main_analyzer.fix_opto_trials_classification(day, regular_trials)

    def clean_pellet_traces(self, data_dict, run):
        """The pellet trace of every trial, with the readings that are not the pellet dropped.

        Runs whose ROI also catches the rail report the rail as a low pellet, and
        on runs marked use_pellet_x the pellet is only believed where it was seen
        in the right half of the frame. Whichever frames are dropped, the moment
        the mouse took the pellet is found again on the cleaned trace.
        """
        n_trials = len(data_dict['cues_trials'])
        if 'pellet_y' not in data_dict:
            # A run recorded without a camera carries no pellet at all
            return [np.zeros(n_trials) for _ in range(n_trials)], [None] * n_trials, 0

        pellet_y = list(data_dict['pellet_y']).copy()
        pellet_x = data_dict['pellet_x']
        increases = list(data_dict['increases']).copy()
        filter_value = max(np.concatenate(pellet_y)) - PELLET_RAISED_MARGIN

        if run.use_pellet_x:
            for i in range(len(pellet_y)):
                problematic_x = np.where((np.array(pellet_x[i]) < 50) & (np.array(pellet_x[i]) > 0))[0]
                if len(problematic_x) > 0:
                    trial_y = np.array(pellet_y[i])
                    pellet_y[i] = [0 if j in problematic_x else trial_y[j] for j in range(len(trial_y))]
                    increases[i] = find_increases(pellet_y[i], self.sec_hz, filter_value)

        for i in range(len(pellet_y)):
            trial = np.array(pellet_y[i])
            if len(np.where((trial > 0) & (trial < filter_value))[0]) >= MIN_STACKED_PELLET_FRAMES:
                print(f'stacked pellet in trial {i}')
                pellet_y[i] = [0 if y < filter_value else y for y in trial]

        return pellet_y, increases, filter_value

    def classify_trials(self, data_dict, day, run, cues):
        """The type of every trial of a run, from its cue and what followed it.

        An opto trigger is always a trigger, whatever else the trial holds, since
        the light state of the whole session is counted off the triggers.
        Otherwise a trial that was disturbed is a problem, and the remaining
        trials are decided by the licks on a fluid cue and by the beam breaks
        together with the pellet trace on a pellet cue.
        """
        licks_fluid = data_dict['licks_water']
        licks_pellet = data_dict['licks_pellet']
        bb_up = data_dict['bb_up']
        bb_down = data_dict['bb_down']
        bb_up_peaks = data_dict['bb_up_peaks']
        bb_down_peaks = data_dict['bb_down_peaks']
        pellet_y, increases, filter_value = self.clean_pellet_traces(data_dict, run)

        trials_signals = []
        pre_frames = self.frames_pre_trial
        cue_frames = self.cue_duration_frames
        only_water = len(np.where(np.array(cues) == day.pellet_signal)[0]) == 0

        for i, cue in enumerate(cues):
            increase = increases[i]

            # A trigger carries the light state of the session, never an outcome
            if cue == day.opto_trigger_signal:
                trials_signals.append(day.opto_trigger)
                continue

            classified = False
            if not only_water:
                if run.ignore_roi:
                    cap_pre_trial = []
                else:
                    cap_pre_trial = np.where(np.array(pellet_y[i][:pre_frames]) != 0.0)[0]
                if (run.roi_stuck_cap and len(cap_pre_trial) > MAX_STUCK_CAP_FRAMES) or (
                        not run.roi_stuck_cap and len(cap_pre_trial) > 0):
                    # The cap was still occupied, so the trial before it did not end cleanly either
                    trials_signals.append(day.problem)
                    if i > 0:
                        trials_signals[-2] = day.problem
                    classified = True

            for trial_signal, trial_classify in [
                [day.omission_fluid_signal, day.omission_water],
                [day.omission_pellet_signal, day.omission_pellet],
                [day.surprise_fluid_signal, day.surprise_fluid],
                [day.neutral_signal, day.neutral]
            ]:
                if cue == trial_signal and not classified:
                    try:
                        if sum(bb_up[i]) > 0 or sum(bb_down[i]) > 0:
                            # Nothing was offered, so a beam break is a leftover pellet
                            trials_signals.append(day.problem)
                        else:
                            trials_signals.append(trial_classify)
                    except IndexError:
                        trials_signals.append(trial_classify)
                    classified = True
                    break

            if classified:
                continue

            if cue == day.surprise_pellet_signal:
                trials_signals.append(day.surprise_pellet)

            # water trials
            elif cue == day.fluid_signal:
                if not only_water and (sum(bb_up[i]) > 0 or sum(bb_down[i]) > 0):
                    trials_signals.append(day.problem)
                elif sum(licks_fluid[i][pre_frames + cue_frames:]) > 0:
                    trials_signals.append(day.drank)
                else:
                    trials_signals.append(day.not_drank)

            # food trials
            elif cue == day.pellet_signal:
                trials_signals.append(self.classify_pellet_trial(
                    day, run, trials_signals, pellet_y, i, increase, licks_pellet, bb_up, bb_down, bb_up_peaks,
                    bb_down_peaks, filter_value, pre_frames))

        if len(cues) != len(trials_signals):
            raise ValueError(f'classified {len(trials_signals)} trials out of {len(cues)} cues')

        if run.ignore_roi:
            manual_classification_food = np.load(join(run.path, 'manual_food.npy'), allow_pickle=True)
            food_index = np.where(np.array(cues) == day.pellet_signal)[0]
            for i, trial in enumerate(food_index):
                trials_signals[trial] = manual_classification_food[i]

        return np.array(trials_signals)

    def classify_pellet_trial(
            self, day, run, trials_signals, pellet_y, i, increase, licks_pellet, bb_up, bb_down, bb_up_peaks,
            bb_down_peaks, filter_value, pre_frames):
        """What the mouse did with the pellet it was offered in one trial.

        The pellet breaks the upper beam on its way into the cap and the lower
        one on its way out, and the trace says where it was in between. A mouse
        that took it leaves a rise in the trace before the gate could have moved
        it, and the licks afterwards say whether it was eaten or only tasted.
        Anything that does not fit one of those stories is a problem.
        """
        bb_up_frames = np.where(np.array(bb_up[i]) == 1)[0]
        bb_down_frames = np.where(np.array(bb_down[i]) == 1)[0]
        pellet_y_array = pellet_y[i]
        pellet_y_frames = np.where(np.array(pellet_y_array) > 0)[0]

        if increase is None and run.no_increases \
                and len(pellet_y_frames) > self.sec_hz * SEC_MIN_PELLET_VISIBLE and bb_down_peaks[i] == 0:
            increase = pellet_y_frames[-1]

        if run.no_camera:
            trial_signal = day.problem

        # If pellet didn't arrive/ wasn't recognized
        elif bb_up_peaks[i] == 0 or len(pellet_y_frames) == 0:
            trial_signal = day.problem

        # If the pellet didn't fall until the last 2 sec
        elif (run.roi_stuck_cap and len(
                [f for f in pellet_y_frames if f > len(pellet_y_array) - self.sec_hz * SEC_TRIAL_END]
        ) > MAX_STUCK_CAP_FRAMES) or (
                not run.roi_stuck_cap
                and pellet_y_frames[-1] > len(pellet_y_array) - self.sec_hz * SEC_TRIAL_END):
            trial_signal = day.problem

        elif bb_up_peaks[i] == 1 and bb_down_peaks[i] == 0:
            trial_signal = self.classify_pellet_not_fallen(
                day, run, pellet_y_array, pellet_y_frames, increase, licks_pellet[i], bb_up_frames, filter_value)

        elif bb_up_peaks[i] == 1 and bb_down_peaks[i] > 0:
            trial_signal = self.classify_pellet_fallen(
                day, run, trials_signals, pellet_y, i, pellet_y_array, pellet_y_frames, increase, licks_pellet[i],
                bb_up_frames, bb_down_frames, filter_value)

        elif bb_up_peaks[i] == 2 and bb_down_peaks[i] == 0:
            if increase is None:
                trial_signal = day.problem
            elif bb_up_frames[0] > increase:
                trial_signal = day.problem
            elif increase < bb_up_frames[0] + self.max_bb_interval and \
                    sum(licks_pellet[i][pre_frames:pellet_y_frames[-1]]) > 0:
                trial_signal = day.ate
            else:
                # other options are problematic
                trial_signal = day.problem
        else:
            # 2 pellets fell, can't determine whether ate or not
            trial_signal = day.problem

        if trial_signal == day.not_ate and not run.constant_pellet_licks and sum(
                licks_pellet[i][pre_frames:pellet_y_frames[-1]]) > 0:
            trial_signal = day.not_ate_licked

        return trial_signal

    def classify_pellet_not_fallen(
            self, day, run, pellet_y_array, pellet_y_frames, increase, licks_pellet, bb_up_frames, filter_value):
        """A pellet that entered the cap and never broke the lower beam.

        Either the mouse took it, or the lower beam missed it falling. A rise
        before the gate could have carried it down is the mouse, and how high the
        pellet was left says whether it was eaten or dropped back.
        """
        if increase is None:
            # Problem with the low beam break
            if run.no_bb_down \
                    and pellet_y_frames[-1] < bb_up_frames[0] + self.max_bb_interval \
                    and sum(licks_pellet[:pellet_y_frames[-1]]) == 0 \
                    and len(pellet_y_frames) > self.sec_hz * SEC_PELLET_IN_CAP:
                return day.not_ate
            return day.problem

        if bb_up_frames[0] > increase:
            # Some recognition problem
            return day.problem

        # Took the pellet before the gate
        if increase < bb_up_frames[0] + self.min_bb_interval:
            if pellet_y_array[pellet_y_frames[-1]] < filter_value:
                # Dropped pellet, if was licked will take care later
                if len(
                        [pellet_y_array[f] for f in pellet_y_frames if pellet_y_array[f] > filter_value]
                ) < 3 and sum(licks_pellet[pellet_y_frames[0]:pellet_y_frames[-1]]) == 0:
                    # pellet dropped, but recognized increase
                    return day.problem
                if run.no_bb_down and \
                        pellet_y_frames[-1] > bb_up_frames[0] + self.min_bb_interval - self.sec_hz * SEC_BB_DOWN_MARGIN:
                    return day.problem
                return day.omission_food_taste
            return day.ate

        # If increased after- gate problem.
        return day.problem

    def classify_pellet_fallen(
            self, day, run, trials_signals, pellet_y, i, pellet_y_array, pellet_y_frames, increase, licks_pellet,
            bb_up_frames, bb_down_frames, filter_value):
        """A pellet that entered the cap and later broke the lower beam.

        The pellet went down the gate, so the question is whether the mouse had
        it first. A rise of its own, far enough from both beams to not be the
        gate, says it did, and the trial is then measured against how far the
        pellet travelled in the trials the mouse is known to have eaten.
        """
        if len(bb_down_frames) == 0:
            # pellet fell very late
            return day.problem

        if bb_up_frames[0] + self.sec_hz > bb_down_frames[0] > pellet_y_frames[-1]:
            # pellet fell before the gate, not crumbles
            return day.problem

        if pellet_y_frames[-1] > bb_up_frames[0] + self.max_bb_interval and increase is None:
            return day.problem

        if pellet_y_frames[-1] < bb_down_frames[0] - self.sec_hz * SEC_BB_DOWN_MARGIN and increase is None:
            # Recognition problem- the pellet disappeared before the bb down, but wasn't taken
            return day.problem

        if increase is None:
            return day.not_ate

        if bb_up_frames[0] > increase:
            # Recognition problem
            return day.problem

        if increase < pellet_y_frames[0] + int(self.sec_hz * SEC_TRACE_START_GAP) and \
                pellet_y_frames[-1] > bb_up_frames[0] + self.min_bb_interval:
            # Problematic recognition, but the pellet was in the cap (gap in the beginning)
            return day.not_ate

        if increase > bb_down_frames[0] - self.sec_hz * SEC_BB_DOWN_MARGIN and \
                bb_down_frames[0] > bb_up_frames[0] + self.min_bb_interval:
            # The increase is just before the bb-down, probably moved with the gate
            return day.not_ate

        if sum(licks_pellet[:pellet_y_frames[-1]]) > 0 or \
                bb_down_frames[0] < bb_up_frames[0] + self.min_bb_interval:
            return self.classify_against_eaten_trials(
                day, trials_signals, pellet_y, i, increase, licks_pellet, bb_down_frames, filter_value)

        if run.no_pellet_licks and increase < bb_down_frames[0] and \
                pellet_y_frames[-1] < bb_down_frames[0] - self.sec_hz * SEC_PELLET_TAKEN_BEFORE_BB_DOWN:
            # When there is no lick recording, but the pellet disappeared before the bb-down
            return day.omission_food_taste

        # Weird case
        return day.problem

    @staticmethod
    def classify_against_eaten_trials(
            day, trials_signals, pellet_y, i, increase, licks_pellet, bb_down_frames, filter_value):
        """Measure a trial against the trials of the run the mouse is known to have eaten in.

        How far the pellet travels when it is taken differs between runs, so the
        trials already classified as eaten or tasted set the distance to beat.
        A trial travelling at least half of it, with licks, was taken.
        """
        if day.ate not in trials_signals and day.omission_food_taste not in trials_signals:
            return day.problem

        ate_trials_index = np.where(
            (np.array(trials_signals) == day.ate) | (np.array(trials_signals) == day.omission_food_taste))[0]
        ate_trials_thresh = []
        for t in ate_trials_index:
            filtered_t = list(filter(lambda y: y > filter_value, pellet_y[t]))
            ate_trials_thresh.append(max(filtered_t) - min(filtered_t))
        thresh_ate = np.median(ate_trials_thresh) / 2

        filtered_y = list(filter(lambda y: y > filter_value, pellet_y[i]))
        if max(filtered_y) - min(filtered_y) > thresh_ate and sum(licks_pellet) > 0:
            if bb_down_frames[-1] < increase:
                # Small crumbles fell at the beginning, but ate the main thing
                return day.ate
            # Took it, didn't eat/ ate part, and dropped back (licks or crumbles)
            return day.omission_food_taste

        return day.problem


def classify_day(day):
    """Classify the trials of every run of the day and save them back into its dictionaries."""
    classifier = TrialsClassifier(day.sec_hz)
    visualizer = BehaviorVisualizer(day.sec_hz)
    data_dicts, dict_paths = day.load_inputs_dict_per_run()

    for i, data_dict in enumerate(data_dicts):
        run = Run(day.runs_paths[i], day.sec_hz, day.is_water_ai14, day.negative_water_voltage)
        data_dict['trials_classification'] = classifier.classify_run(data_dict, day, run)
        np.save(dict_paths[i], data_dict)
        visualizer.save_behavioral_plots(data_dict, run)
        print(f'classified trials for {run.name}')

    print(f'finished classifying {day.mouse_name} {day.name}')


def main():
    for mouse_dict in MICE:
        experiments_days = [mouse_dict[key] for key in mouse_dict.keys() if 'days' in key]
        for days in experiments_days:
            mouse = Mouse(mouse_dict, days)
            for day in mouse.days:
                classify_day(day)


if __name__ == '__main__':
    main()
