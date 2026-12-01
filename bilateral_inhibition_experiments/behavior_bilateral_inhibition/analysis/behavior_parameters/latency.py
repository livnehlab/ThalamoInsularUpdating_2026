import numpy as np
from os.path import join
from scipy.stats import ttest_rel
import matplotlib.pyplot as plt
plt.rcParams['svg.fonttype'] = 'none'

from core.configurations import *
from core.mouse import Mouse
from analysis.behavior_parameters.analyzer import Analyzer

DAYS = 'water_days'
FIG_PATH = join(BASE_PATH, 'figures', 'satiation_index')


class LatencyOptoBehavior:
    """Compare latency to first lick (frames from the start of the cue to the
    first water lick) between a control day and an opto day, for one mouse."""

    def __init__(self, mouse):
        self.mouse = mouse
        self.days = mouse.days
        self.frame_rate = FRAME_RATE
        self.analyzer = Analyzer(self.frame_rate)

    def analyze_single_day(self, day, test_trials):
        """Compute this day's baseline and test latency-to-first-lick values.

        Latency is measured from frame_rate*2 (start of the cue) to the first
        water lick; trials with no lick get NaN (excluded via
        nanmean below). Baseline is the mean latency over all trials before
        the LED/opto period starts. Test is the mean over the test_trials
        window (from Analyzer.select_windows_by_control, computed on day 0)
        - if that window extends past this day's actual trial count, falls
        back to the last trials of the same window size instead.
        """
        day_data = day.day_data()
        full_licks, _, water_index = self.analyzer.find_last_drank_and_water_trials(day_data)
        start_light = [i for i, t in enumerate(water_index) if sum(day_data['led'][t]) > 0][0]
        latency = []
        for trial in full_licks:
            first_lick = np.where(trial[self.frame_rate * 2:] == 1)[0]
            if len(first_lick) > 0:
                latency.append(first_lick[0])
            else:
                latency.append(np.nan)
        if test_trials[1] > len(full_licks):
            window = test_trials[1] - test_trials[0]
            test_values = np.nanmean(latency[-window:])
        else:
            test_values = np.nanmean(latency[test_trials[0]:test_trials[1]])
        return np.nanmean(latency[:start_light]), test_values

    def analyze(self):
        """Return (control, opto), each a (baseline, test) pair of mean
        latency-to-first-lick, using test/control windows defined from day 0."""
        bl_trials, test_trials = self.analyzer.select_windows_by_control(self.days[0])
        control_ant_licks = self.analyze_single_day(self.days[0], test_trials)
        opto_ant_licks = self.analyze_single_day(self.days[1], test_trials)
        return control_ant_licks, opto_ant_licks


def barplot_summary(all_mice_control, all_mice_opto):
    """Plot control vs. opto lick latency across all mice: test values
    normalized to each mouse's own baseline. Mice with a zero baseline, or a
    NaN test value (no lick detected in that window), in either condition are
    excluded. The comparison uses a one-tailed paired t-test.
    """
    # remove mice with BL == 0 in either condition
    valid_idx = [
        i for i, (ctrl, opto) in enumerate(zip(all_mice_control, all_mice_opto))
        if ctrl[0] != 0 and opto[0] != 0
           and not np.isnan(ctrl[1]) and not np.isnan(opto[1])
    ]

    all_mice_control = [all_mice_control[i] for i in valid_idx]
    all_mice_opto = [all_mice_opto[i] for i in valid_idx]

    # normalized values (test / BL)
    ctrl_test_n = [m[1] / m[0] for m in all_mice_control]
    opto_test_n = [m[1] / m[0] for m in all_mice_opto]

    # paired t-test (one-tailed)
    _, p_norm = ttest_rel(ctrl_test_n, opto_test_n)
    p_norm = p_norm / 2

    fig, ax = plt.subplots(figsize=(6, 6))
    fig.suptitle('summary latency', size=16)

    norm_groups = [ctrl_test_n, opto_test_n]
    x_pos = [0, 0.8]
    colors = ['dimgray', 'darkgreen']
    labels = ['Control test / BL', 'Opto test / BL']

    means = [np.nanmean(g) for g in norm_groups]
    ax.bar(x_pos, means, color=colors, width=0.5, zorder=2)
    sems = [np.nanstd(g) / np.sqrt(len(g)) for g in norm_groups]
    ax.errorbar(x_pos, means, yerr=sems, fmt='none', color='black', capsize=5, linewidth=1.5, zorder=5)
    ax.set_yticks([0, 1, 2, 3])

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
    plt.savefig(join(FIG_PATH, 'summary_latency.jpg'), dpi=150)
    plt.savefig(join(FIG_PATH, 'summary_latency.svg'))
    plt.close()


def main():
    all_control, all_opto = [], []
    for mouse_dict in ALL_MICE:
        if DAYS not in mouse_dict.keys():
            continue
        mouse = Mouse(mouse_dict, mouse_dict[DAYS])
        control, opto = LatencyOptoBehavior(mouse).analyze()
        all_control.append(control)
        all_opto.append(opto)
        print(f'finished {mouse.name}')
    barplot_summary(all_control, all_opto)


if '__main__' == __name__:
    main()