"""Pupil response of the opto week, the control day against the opto day.

The delta of a trial is the pupil in the window after the reward against its baseline
before the cue.
"""
import numpy as np
import matplotlib.pyplot as plt
from os.path import join
from scipy.stats import ttest_rel

from core.config import *
from core.mouse import Mouse
from core.main_analyzer import MainAnalyzer
from core.experiment_constants import ExperimentConstants

plt.rcParams['svg.fonttype'] = 'none'

# Mice whose videos are of good enough quality
MICE = {'water': [MOUSE_YP64, MOUSE_YP81, MOUSE_YP83, MOUSE_YP84, MOUSE_YP86],
        'food': [MOUSE_YP83, MOUSE_YP84, MOUSE_YP86]}
REWARDS = ('water', 'food')

PATH = join(RESULTS_PATH, 'opto_thalamus', 'opto_behavior')
DAY_LABELS = ['control', 'opto']

SEC_RESPONSE_WINDOW = 2  # seconds averaged from the reward delivery onwards
MIN_VALID_FRAMES = 5  # frames a window needs to hold a pupil measurement in
N_TRIALS_LIGHT_OFF = 2  # trials dropped from the offset of the light onwards


class RewardPupilDelta(ExperimentConstants):
    """Pupil deltas of one mouse, on the control day and on the opto day."""

    def __init__(self, mouse, reward_type, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.mouse = mouse
        self.reward = reward_type
        # Only the second control day is compared to the opto day
        relevant_days = [day for day in mouse.days if day.name[-1] != 'b']
        self.control_day = relevant_days[1]
        self.opto_day = relevant_days[2]
        self.sec_hz = mouse.sec_hz
        self.main_analyzer = MainAnalyzer(self.sec_hz)
        self.frames_pre_trial = self.main_analyzer.frames_pre_trial
        self.frames_reward_delivery = self.main_analyzer.frames_pre_trial + self.main_analyzer.cue_frames
        self.frames_response_window = int(self.sec_hz * SEC_RESPONSE_WINDOW)

    @staticmethod
    def load_pupil(day):
        """The pupil trace of every trial of one day."""
        return np.load(join(day.data_dir_path, 'pupil_trials.npy'), allow_pickle=True)[()]['filtered_trials']

    def day_analysis(self, day):
        """Pupil delta of every trial of one day the mouse consumed the reward in."""
        trials_type = day.load_data_dict()['trials_classification']
        full_trials = self.main_analyzer.fix_opto_trials_classification(day, trials_type)
        # Only trials between two light pulses are taken
        if self.reward == 'water':
            relevant_trials = np.where(full_trials == day.drank_between_light)[0]
        else:
            relevant_trials = np.where(full_trials == day.ate_between_light)[0]
        pupil_trials = self.load_pupil(day)

        all_opto_timing = np.where(trials_type == day.opto_trigger)[0]
        opto_off = [trial for i, trial in enumerate(all_opto_timing) if i % 2 != 0]
        # The pupil is still recovering from the light right after it goes off
        problematic_trials = np.hstack([np.arange(trial, trial + N_TRIALS_LIGHT_OFF) for trial in opto_off])
        final_trials = [i for i in relevant_trials if i not in problematic_trials]

        deltas = []
        for i in final_trials:
            pupil_trial = pupil_trials[i]
            response, baseline = np.nan, np.nan
            baseline_window = pupil_trial[:self.frames_pre_trial]
            reward_window = pupil_trial[
                self.frames_reward_delivery: self.frames_reward_delivery + self.frames_response_window]
            if sum(~np.isnan(baseline_window)) > MIN_VALID_FRAMES:
                baseline = np.nanmean(baseline_window)
            if sum(~np.isnan(reward_window)) > MIN_VALID_FRAMES:
                response = np.nanmean(reward_window)
            deltas.append(response - baseline)
        return deltas

    def run(self):
        """The deltas of the control day and of the opto day."""
        return self.day_analysis(self.control_day), self.day_analysis(self.opto_day)


def visualize_summary_mean(mice, reward):
    """Mean pupil delta of every mouse, the control day against the opto day."""
    mean_mice = [[np.nanmean(day_deltas) for day_deltas in mouse] for mouse in mice]
    ttest = ttest_rel([mouse[0] for mouse in mean_mice], [mouse[1] for mouse in mean_mice])[1]
    responses_by_trials_type = [[mouse[day] for mouse in mean_mice] for day in range(len(DAY_LABELS))]

    plt.figure(figsize=[20, 15])
    plt.suptitle(f'Summary mean pupil deltas - {reward}, p-{round(ttest, 3)}')

    mean_trials = [np.mean(day) for day in responses_by_trials_type]
    sems = [np.std(day) / np.sqrt(len(day)) for day in responses_by_trials_type]
    plt.bar(DAY_LABELS, mean_trials, color=['darkgray', 'darkred'], yerr=sems, capsize=5)
    for mouse in mean_mice:
        plt.scatter(DAY_LABELS, mouse, color='black')
        plt.plot(DAY_LABELS, mouse, color='black')

    plt.savefig(join(PATH, f'summary_mean_{reward}_pupil_deltas.jpg'))
    plt.close()


def main():
    """Pupil deltas of every mouse with good videos, for both rewards."""
    for reward in REWARDS:
        days = f'opto_{reward}_days'
        mice_deltas = []
        for mouse_dict in MICE[reward]:
            mouse = Mouse(mouse_dict, mouse_dict[days])
            mice_deltas.append(RewardPupilDelta(mouse, reward).run())
            print(f'finished {mouse.name}')
        visualize_summary_mean(mice_deltas, reward)


if __name__ == '__main__':
    main()
