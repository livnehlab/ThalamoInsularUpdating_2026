"""Anticipatory licking of every mouse, summarised as bars per trial type.

Sits in behavior/, one of the analysis folders built on core/. Measures the lick
rate in the window before the reward arrives, normalises it to the lick rate of
the matching satiated day, and draws one figure for the thirsty day and one for
the hungry day, pooled over mice.
"""
import numpy as np
from os.path import join
from scipy import stats
import matplotlib.pyplot as plt

from core.config import *
from core.mouse import Mouse
from core.run import Run
from core.experiment_constants import ExperimentConstants

MICE = ALL_MICE
DAYS = 'needs_days'

# Keeps the text of the saved svg editable instead of flattening it into paths
plt.rcParams['svg.fonttype'] = 'none'

# Only the first trials of a session are used, while the motivation of the mouse
# is still high
MAX_TRIALS = 20

# The anticipatory window starts here and runs to the end of the cue, so it sits
# close enough to the reward to catch the licking that anticipates it
WINDOW_START_SEC = 3


class AnticipatoryLicks(ExperimentConstants):
    """The anticipatory lick rate of one mouse, per trial type and per day."""

    def __init__(self, mouse, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.mouse = mouse
        self.days = self.mouse.days
        self.sec_hz = mouse.sec_hz
        self.max_trials = MAX_TRIALS

    def find_licks(self, lick_trials, end_frames, food_trial=False):
        """Mean lick rate over the anticipatory window, across the given trials.

        Licks are counted as rising edges, so a lick held over several frames counts
        once. On food trials the window ends at pellet arrival for
        that trial, since the pellet does not arrive at a fixed time.
        """
        if not lick_trials:
            return 0
        window_start = self.sec_hz * WINDOW_START_SEC
        default_end = self.sec_hz * (self.sec_pre_trial + self.cue_duration)
        licks_per_trial = []
        for i_trial, trial in enumerate(lick_trials):
            end = end_frames[i_trial] if food_trial else default_end
            segment = np.asarray(trial[window_start:end], dtype=np.int8)
            # count rising edges: positions where current=1 and previous=0
            n_licks = int(np.count_nonzero(np.diff(segment, prepend=0) == 1))
            duration = (end - window_start) / self.sec_hz
            licks_per_trial.append(n_licks / duration if n_licks else 0)
        return float(np.mean(licks_per_trial))

    def load_licks(self, day, special_day=None):
        """The anticipatory lick rates of one day.

        With special_day set, returns the single rate of the rewarded licks of that
        day, which the other days are normalised against. Otherwise returns a water
        rate and a pellet rate for each of the water, food and neutral trials. Water
        until the end of the cue, food until pellet arrived.
        """
        data_dict = day.load_data_dict()
        classification = data_dict['trials_classification']
        water_licks = data_dict['water_licks']
        food_licks = data_dict['pellet_licks']
        pellet_y = data_dict['pellet_y']

        index_drank = np.where(classification == day.drank)[0][:self.max_trials]
        index_ate = np.where(
            (classification == day.ate) | (classification == day.omission_food_taste)
        )[0][:self.max_trials]
        index_neutral = np.where(classification == day.neutral)[0][:self.max_trials]

        if special_day == 'water':
            return self.find_licks([water_licks[i] for i in index_drank], [])

        cue_end = self.sec_hz * (self.sec_pre_trial + self.cue_duration)
        pellet_arrived = [max(np.where(np.array(pellet_y[t]) > 0)[0][0], cue_end) for t in index_ate]

        if special_day == 'food':
            return self.find_licks([food_licks[i] for i in index_ate], pellet_arrived, True)

        median_end = int(np.median(pellet_arrived)) if len(pellet_arrived) else cue_end

        all_licks = []
        for i, index in enumerate([index_drank, index_ate, index_neutral]):
            licks_water = self.find_licks([water_licks[t] for t in index], [])
            window_ends = pellet_arrived if i == 1 else [median_end] * len(index)
            licks_pellet = self.find_licks([food_licks[j] for j in index], window_ends, True)
            all_licks.append([licks_water, licks_pellet])
        return all_licks

    def normalize_licks(self, water_trial_licks, food_trial_licks, neutral_trial_licks,
                        water_rate, food_rate):
        """Divide the rates of each trial type by the rates of the satiated days.

        Each argument is the water rate and the pellet rate of one trial type. A
        rate of None, meaning the pellet licks of that day are not usable, stays
        None.
        """
        def norm(val, rate):
            """One rate over its reference rate, keeping None as None."""
            return val / rate if val is not None else None
        return (
            [norm(water_trial_licks[0], water_rate), norm(water_trial_licks[1], food_rate)],
            [norm(food_trial_licks[0], water_rate), norm(food_trial_licks[1], food_rate)],
            [norm(neutral_trial_licks[0], water_rate), norm(neutral_trial_licks[1], food_rate)],
        )

    def run(self):
        """The normalised anticipatory lick rates of the thirsty and the hungry day."""
        max_water_rate = self.load_licks(self.days[1], 'water')
        max_food_rate = self.load_licks(self.days[3], 'food')
        licks_rate = []
        for day in [self.days[0], self.days[2]]:
            water_trial_licks, food_trial_licks, neutral_trial_licks = self.load_licks(day)
            runs = [Run(path, self.sec_hz) for path in day.runs_paths]
            if any(r.no_pellet_licks or r.constant_pellet_licks for r in runs):
                water_trial_licks[1] = food_trial_licks[1] = neutral_trial_licks[1] = None
            licks_rate.append(
                self.normalize_licks(water_trial_licks, food_trial_licks, neutral_trial_licks,
                                     max_water_rate, max_food_rate))
        return licks_rate


def visualize_all_mice(all_mice, day_type):
    """Draw and save the pooled bars of one day type, one panel per trial type.

    Each panel holds the mean water and pellet lick rate over mice, the paired
    t-test between them, and a line per mouse.
    """
    water_trials = [m[0] for m in all_mice]
    food_trials = [m[1] for m in all_mice]
    neutral_trials = [m[2] for m in all_mice]

    titles = ['water trials', 'food trials', 'neutral trials']
    x_labels = ['water licks', 'food licks']
    colors = ['darkblue', 'darkred']

    fig, axes = plt.subplots(1, 3, figsize=(30, 20))
    fig.suptitle(f'Summary anticipatory licking {day_type}', fontsize=30)

    # Collect all lick values across all trial types to compute a global y max
    all_licks = []
    for trial in [water_trials, food_trials, neutral_trials]:
        all_licks += [m[0] for m in trial if m[0] is not None]
        all_licks += [m[1] for m in trial if m[1] is not None]

    global_ymax = max(all_licks) + 0.3
    global_ymin = -0.1

    # Build tick array from 0 upward in steps of 0.5, padded to cover the range
    yticks = np.arange(0, global_ymax + 0.5, 0.5)

    for ax, trial, title in zip(axes, [water_trials, food_trials, neutral_trials], titles):
        water_licks = [m[0] for m in trial if m[0] is not None]
        food_licks = [m[1] for m in trial if m[1] is not None]
        valid_idx = [i for i, m in enumerate(trial)
                     if m[0] is not None and m[1] is not None]
        p_value = stats.ttest_rel(
            [trial[i][0] for i in valid_idx],
            [trial[i][1] for i in valid_idx]
        )[1] / 2
        ax.set_title(f'{title}, p_value: {round(p_value, 3)}', fontsize=25)
        for i in valid_idx:
            ax.plot(x_labels, trial[i], c='gray', alpha=0.3)
        ax.bar(x_labels,
               [np.mean(water_licks), np.mean(food_licks)],
               color=colors,
               yerr=[np.std(water_licks) / np.sqrt(len(water_licks)),
                     np.std(food_licks) / np.sqrt(len(food_licks))],
               capsize=5)
        ax.set_ylim([global_ymin, global_ymax])
        ax.set_yticks(yticks)
        ax.set_ylabel('licks rate (normalized to reward-lick in the relevant day)', fontsize=20)
        ax.tick_params(axis='both', labelsize=20)

    plt.savefig(join(RESULTS_PATH, 'behavior', 'anticipatory_licking',
                     f'{day_type}_summary_anticipatory_licking.svg'))
    plt.savefig(join(RESULTS_PATH, 'behavior', 'anticipatory_licking',
                     f'{day_type}_summary_anticipatory_licking.jpg'))
    plt.close()


def main():
    """Pool the anticipatory licking of every mouse that took part in the needs experiment."""
    thirst_day, hunger_day = [], []
    for mouse_dict in MICE:
        if DAYS in mouse_dict:
            mouse = Mouse(mouse_dict, mouse_dict[DAYS])
            thirst, hunger = AnticipatoryLicks(mouse).run()
            thirst_day.append(thirst)
            hunger_day.append(hunger)
            print(f'{mouse.name} done')
    visualize_all_mice(thirst_day, 'thirst')
    visualize_all_mice(hunger_day, 'hunger')


if __name__ == '__main__':
    main()
