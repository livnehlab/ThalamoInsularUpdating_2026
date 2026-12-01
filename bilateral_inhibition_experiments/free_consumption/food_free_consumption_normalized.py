import numpy as np
from os.path import join
import matplotlib.pyplot as plt
from scipy.stats import ttest_rel
from statsmodels.stats.multitest import multipletests
plt.rcParams['svg.fonttype'] = 'none'

from configurations import *
FIG_PATH = join(MAIN_FIG_PATH, 'food_free_consumption', 'normalized')

CORRECTION = 'holm'  # or 'fdr_bh' for Benjamini-Hochberg


def change_in_consumption(values):
    """Convert raw remaining-food measurements into cumulative amount eaten
    (baseline minus each later measurement). Missing measurements (None)
    become NaN so every timepoint stays in its original position."""
    if values is None:
        return None
    baseline = values[0]
    return [np.nan if v is None else baseline - v for v in values]


def normalize_to_control(control, opto):
    """Both curves of one mouse as % of its control consumption at the last
    available control measurement. Mice without control data can't be
    normalized and are returned as (None, None)."""
    control_at_end = last_value(control)
    if control_at_end is None or control_at_end == 0:
        return None, None
    norm = lambda series: None if series is None else [v / control_at_end * 100 for v in series]
    return norm(control), norm(opto)


def to_matrix(series_list, n_points=None):
    """Stack per-mouse series of unequal length into a (mice x timepoints)
    array, padding missing timepoints with NaN."""
    if n_points is None:
        n_points = max(len(s) for s in series_list)
    matrix = np.full((len(series_list), n_points), np.nan)
    for i, s in enumerate(series_list):
        matrix[i, :len(s)] = s
    return matrix


def mean_sem(matrix):
    """Mean and SEM per timepoint, using only the mice that have a value there."""
    n = np.sum(~np.isnan(matrix), axis=0)
    mean = np.nanmean(matrix, axis=0)
    sem = np.nanstd(matrix, axis=0) / np.sqrt(n)
    return mean, sem


def last_value(series):
    """Last non-missing value of a series, or None if there is none."""
    if series is None:
        return None
    valid = [v for v in series if not np.isnan(v)]
    return valid[-1] if valid else None


def create_summary_plot(all_values, p_corrected):
    """Plot mean +/- SEM normalized food consumption (% of control) across mice, control
    vs. opto, over the measurement timepoints. Corrected p-values (one per
    timepoint after baseline) are shown in the title."""
    mean_c, sem_c = mean_sem(to_matrix([m[0] for m in all_values if m[0] is not None]))
    mean_o, sem_o = mean_sem(to_matrix([m[1] for m in all_values if m[1] is not None]))

    p_text = [round(float(p), 3) for p in p_corrected[1:]]
    plt.figure(figsize=(10, 7))
    plt.suptitle(f'Summary - food consumption, p ({CORRECTION}-corrected)={p_text}', fontsize=14)
    plt.plot(mean_c, color='darkgray', label='control')
    plt.fill_between(np.arange(len(mean_c)), mean_c - sem_c, mean_c + sem_c, color='lightgray', alpha=0.5)
    plt.plot(mean_o, color='darkred', label='opto')
    plt.fill_between(np.arange(len(mean_o)), mean_o - sem_o, mean_o + sem_o, color='lightcoral', alpha=0.5)
    plt.axhline(100, color='gray', linestyle='--', linewidth=0.8)
    plt.ylabel('% of control')
    plt.legend()
    plt.savefig(join(FIG_PATH, 'summary_food_consumption.jpg'))
    plt.savefig(join(FIG_PATH, 'summary_food_consumption.svg'))
    plt.close()


def test_significance(all_values):
    """One-tailed paired t-test between control and opto at each timepoint
    (excluding the baseline, which is 0 by definition), using the mice that
    have a value at that timepoint in both conditions. P-values are then
    corrected for multiple comparisons across timepoints.

    Returns (p_raw, p_corrected), each an array with one entry per timepoint;
    NaN where no test was run (baseline, or fewer than 2 paired mice)."""
    paired = [m for m in all_values if m[0] is not None and m[1] is not None]
    n_points = max(len(s) for m in paired for s in m)
    control = to_matrix([m[0] for m in paired], n_points)
    opto = to_matrix([m[1] for m in paired], n_points)

    p_raw = np.full(n_points, np.nan)
    for t in range(1, n_points):
        mask = ~np.isnan(control[:, t]) & ~np.isnan(opto[:, t])
        if mask.sum() < 2:
            continue
        p_raw[t] = ttest_rel(control[mask, t], opto[mask, t]).pvalue / 2

    p_corrected = np.full(n_points, np.nan)
    valid = ~np.isnan(p_raw)
    if valid.any():
        p_corrected[valid] = multipletests(p_raw[valid], method=CORRECTION)[1]
    return p_raw, p_corrected


def main():
    """Run the food-consumption analysis: per-mouse cumulative consumption
    normalized to control, per-timepoint significance with
    multiple-comparisons correction, and the group summary plot."""
    all_values = []
    mouse_names = list(FOOD_MICE.keys())

    for mouse in mouse_names:
        mouse_dict = FOOD_MICE[mouse]
        control_values = change_in_consumption(mouse_dict['control'])
        opto_values = change_in_consumption(mouse_dict['opto'])
        all_values.append(list(normalize_to_control(control_values, opto_values)))
        print(f'finished {mouse}')

    p_raw, p_corrected = test_significance(all_values)
    for t, (pr, pc) in enumerate(zip(p_raw, p_corrected)):
        if not np.isnan(pr):
            print(f'timepoint {t}: p_raw={pr:.3f}, p_{CORRECTION}={pc:.3f}')
    create_summary_plot(all_values, p_corrected)


if '__main__' == __name__:
    main()
