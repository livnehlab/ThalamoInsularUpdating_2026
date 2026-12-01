import json
import numpy as np
from os.path import join
from scipy.stats import ttest_rel
import matplotlib.pyplot as plt
plt.rcParams['svg.fonttype'] = 'none'

from core.configurations import *
from core.mouse import Mouse

DAYS = 'food_days'
FIG_PATH = join(BASE_PATH, 'figures', 'satiation_index', 'latency_food')


class FoodLatencyOptoBehavior:
    """Compare latency to eating (frames from cue to the first bite, per
    load_eating_latency) between a control day and an opto day, for one mouse."""

    def __init__(self, mouse):
        self.mouse = mouse
        self.days = mouse.days
        self.frame_rate = FRAME_RATE

    def load_eating_latency(self, day):
        """Load per-trial eating latency (in frames) for ATE trials from
        this day's eating_moments.json, in trial order."""
        with open(join(day.path, 'eating_moments.json'), 'r') as f:
            eating_moments = json.load(f)

        eating_times = [t_rel for trial_idx, frame_no, t_rel in eating_moments]
        return eating_times

    def analyze_single_day(self, day, test_trials):
        """Compute this day's baseline and test eating-latency values.

        Builds a per-food-trial latency list (NaN for trials that weren't
        classified as ATE), matching each ATE trial in order to its entry
        in eating_moments.json (asserts the counts match). Baseline is the
        mean latency over all trials before the LED/opto period starts.
        Test is the mean over the test_trials window (from
        select_windows_by_control, computed on day 0) - if that window
        extends past this day's actual trial count, falls back to the last
        trials of the same window size instead.
        """
        day_data = day.day_data()
        food_index = np.where(day_data['cues'] == FOOD_SIGNAL)[0]
        ate_index = np.where(day_data['trials_type'] == ATE)[0]
        latency_ate = self.load_eating_latency(day)
        assert len(latency_ate) == len(ate_index)
        start_light = [i for i, t in enumerate(food_index) if sum(day_data['led'][t]) > 0][0]

        latency = []
        current_latency = 0
        for i in food_index:
            if i in ate_index:
                latency.append(latency_ate[current_latency])
                current_latency += 1
            else:
                latency.append(np.nan)

        if test_trials[1] > len(latency):
            window = test_trials[1] - test_trials[0]
            test_values = np.nanmean(latency[-window:])
        else:
            test_values = np.nanmean(latency[test_trials[0]:test_trials[1]])
        return np.nanmean(latency[:start_light]), test_values

    def select_windows_by_control(self, day):
        """Select comparable control-period and opto-period trial windows
        for this day, analogous to Analyzer.select_windows_by_control but
        based on food/ATE trials instead of water/drank trials.

        n_start is the index (within food trials) of the last control-period
        trial (right before the LED/opto period begins). The test window is
        [last_ate_index - n_test, last_ate_index]: the trials leading up to
        the last ATE trial, sized to a quarter of the full opto period but
        capped at n_start.
        """
        day_data = day.day_data()
        food_index = np.where(day_data['cues'] == FOOD_SIGNAL)[0]
        last_ate_index = np.where(food_index == np.where(day_data['trials_type'] == ATE)[0][-1])[0][0]
        n_start = [i for i, t in enumerate(food_index) if sum(day_data['led'][t]) > 0][0] - 1
        total_light_period = last_ate_index - n_start
        n_test = min(int(total_light_period / 4), n_start)
        return n_start, [last_ate_index - n_test, last_ate_index]

    def analyze(self):
        """Return (control, opto), each a (baseline, test) pair of mean
        eating latency, using test/control windows defined from day 0."""
        bl_trials, test_trials = self.select_windows_by_control(self.days[0])
        control_latency_food = self.analyze_single_day(self.days[0], test_trials)
        opto_latency_food = self.analyze_single_day(self.days[1], test_trials)
        return control_latency_food, opto_latency_food


def barplot_summary(all_mice_control, all_mice_opto):
    """Plot control vs. opto eating latency across all mice: test values
    normalized to each mouse's own baseline. Mice with a zero baseline, or a
    NaN test value, in either condition are excluded. The comparison uses
    a one-tailed paired t-test.
    """
    # remove mice with BL == 0 in either condition
    valid_idx = [
        i for i, (ctrl, opto) in enumerate(zip(all_mice_control, all_mice_opto))
        if ctrl[0] != 0 and opto[0] != 0
           and not np.isnan(ctrl[1]) and not np.isnan(opto[1])
    ]

    all_mice_control = [all_mice_control[i] for i in valid_idx]
    all_mice_opto    = [all_mice_opto[i]    for i in valid_idx]

    # normalized values (test / BL)
    ctrl_test_n = [m[1] / m[0] for m in all_mice_control]
    opto_test_n = [m[1] / m[0] for m in all_mice_opto]

    # paired t-test (one-tailed)
    _, p_norm = ttest_rel(ctrl_test_n, opto_test_n)
    p_norm = p_norm / 2

    fig, ax = plt.subplots(figsize=(6, 6))
    fig.suptitle('summary latency food', size=16)

    norm_groups = [ctrl_test_n, opto_test_n]
    x_pos  = [0, 0.8]
    colors = ['dimgray', 'darkgreen']
    labels = ['Control test / BL', 'Opto test / BL']

    means = [np.nanmean(g) for g in norm_groups]
    ax.bar(x_pos, means, color=colors, width=0.5, zorder=2)
    sems = [np.nanstd(g) / np.sqrt(len(g)) for g in norm_groups]
    ax.errorbar(x_pos, means, yerr=sems, fmt='none', color='black', capsize=5, linewidth=1.5, zorder=5)
    ax.set_yticks([0, 0.5, 1, 1.5])

    for ctrl_val, opto_val in zip(ctrl_test_n, opto_test_n):
        ax.plot(
            x_pos,
            [ctrl_val, opto_val],
            c='gray', alpha=0.4, linewidth=1, zorder=3
        )
        ax.scatter(
            x_pos,
            [ctrl_val, opto_val],
            c='gray', alpha=0.4, s=20, zorder=4
        )

    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels, rotation=15, ha='right')
    ax.set_ylabel('normalized latency')
    ax.set_title(f'Normalized to BL  |  p={p_norm:.3f}')
    ax.spines[['top', 'right']].set_visible(False)

    plt.tight_layout()
    plt.savefig(join(FIG_PATH, 'summary_latency_food.jpg'), dpi=150)
    plt.savefig(join(FIG_PATH, 'summary_latency_food.svg'))
    plt.close()


def main():
    all_control, all_opto = [], []
    for mouse_dict in ALL_MICE:
        if DAYS not in mouse_dict.keys():
            continue
        mouse = Mouse(mouse_dict, mouse_dict[DAYS])
        control, opto = FoodLatencyOptoBehavior(mouse).analyze()
        all_control.append(control)
        all_opto.append(opto)
        print(f'finished {mouse.name}')
    barplot_summary(all_control, all_opto)


if '__main__' == __name__:
    main()