import re
import numpy as np
from scipy import io
from os import listdir
from os.path import join
from scipy.stats import ttest_rel
from statsmodels.stats.multitest import multipletests
from matplotlib import pyplot as plt
import matplotlib

matplotlib.rcParams['svg.fonttype'] = 'none'
matplotlib.rcParams['path.simplify'] = True
matplotlib.rcParams['path.simplify_threshold'] = 1.0

from configurations import *
FIG_PATH = join(MAIN_FIG_PATH, 'water_free_normalized')

DOWNSAMPLE = 100         # plot one point per 100 ms — visually identical for cumulative curves
CTRL_COLOR = 'darkgray'
OPTO_COLOR = 'darkred'

MAX_MINUTES = 20
MAX_SAMPLES = MAX_MINUTES * 60 * FRAME_RATE   # 1 200 000 samples
TIMEPOINTS_MIN = [0, 5, 10, 15, 20]

CORRECTION = 'holm'    # multiple-comparisons correction across timepoints ('fdr_bh' for Benjamini-Hochberg)


# ── helpers ───────────────────────────────────────────────────────────────────

def ds(arr):
    """Downsample array for plotting."""
    return arr[::DOWNSAMPLE]


def minutes_axis(n_samples):
    """Return a minutes x-axis for a downsampled array of length n_samples."""
    return np.arange(n_samples) * DOWNSAMPLE / (60 * FRAME_RATE)


# ── data loading ──────────────────────────────────────────────────────────────

def find_licks(data):
    trial_keys = sorted((k for k in data if re.fullmatch(r'Trial\d+', k)), key=lambda k: int(k[5:]))
    all_trials = np.hstack([
        np.hstack(data[t][0][0][10][0][0][11][0][0][0]) for t in trial_keys
    ])
    rising = (all_trials == 1) & (np.concatenate([[0], all_trials[:-1]]) == 0)
    return rising.astype(np.int8), int(rising.sum())


def analyze_day(mouse, day, base_path):
    day_dir = join(base_path, mouse, day)
    mat_path = next(join(day_dir, f) for f in listdir(day_dir) if f.endswith('.mat'))
    mat = io.loadmat(mat_path)
    licks_fluid, n_licks = find_licks(mat)
    cum_licks = np.cumsum(licks_fluid)[:MAX_SAMPLES]   # trim to 20 min
    return cum_licks


# ── plotting ──────────────────────────────────────────────────────────────────

def _plot_cumulative_group(ax, mean_c, sem_c, mean_o, sem_o, ylabel, title=''):
    xc = minutes_axis(len(mean_c))
    xo = minutes_axis(len(mean_o))
    ax.plot(xc, mean_c, color=CTRL_COLOR, label='Control')
    ax.fill_between(xc, mean_c - sem_c, mean_c + sem_c, color='lightgray', alpha=0.5)
    ax.plot(xo, mean_o, color=OPTO_COLOR, label='Opto')
    ax.fill_between(xo, mean_o - sem_o, mean_o + sem_o, color='lightcoral', alpha=0.5)
    ax.set_xlabel('Minutes')
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)
    ax.legend(fontsize=9)


def _annotate_ttests(ax, ctrl_curves, opto_curves, ttest_results, y_offset_frac=0.07):
    ax.figure.canvas.draw()
    ymin, ymax = ax.get_ylim()
    offset = (ymax - ymin) * y_offset_frac
    mean_c = ctrl_curves.mean(0)
    mean_o = opto_curves.mean(0)
    sem_c  = ctrl_curves.std(0) / np.sqrt(len(ctrl_curves))
    sem_o  = opto_curves.std(0) / np.sqrt(len(opto_curves))

    for t_min, p in ttest_results.items():
        idx_c = min(int(t_min * 60 * FRAME_RATE), ctrl_curves.shape[1] - 1)
        idx_o = min(int(t_min * 60 * FRAME_RATE), opto_curves.shape[1] - 1)
        y_top = max(mean_c[idx_c] + sem_c[idx_c],
                    mean_o[idx_o] + sem_o[idx_o]) + offset
        label = 'n/a' if np.isnan(p) else ('p<.001' if p < 0.001 else f'p={p:.3f}')
        ax.text(t_min, y_top, label, ha='center', va='bottom', fontsize=8)


def timepoint_ttests(ctrl_curves, opto_curves, label):
    """One-tailed paired t-test at each fixed timepoint, corrected for multiple
    comparisons across timepoints. Minute 0 is 0 vs 0 for every mouse, so it
    is not tested (NaN, shown as n/a)."""
    raw_p = []
    for t in TIMEPOINTS_MIN:
        if t == 0:
            raw_p.append(np.nan)
            continue
        ic = min(int(t * 60 * FRAME_RATE), ctrl_curves.shape[1] - 1)
        io_ = min(int(t * 60 * FRAME_RATE), opto_curves.shape[1] - 1)
        raw_p.append(ttest_rel(ctrl_curves[:, ic], opto_curves[:, io_]).pvalue / 2)

    raw_p = np.array(raw_p)
    corrected = np.full_like(raw_p, np.nan)
    valid = ~np.isnan(raw_p)
    corrected[valid] = multipletests(raw_p[valid], method=CORRECTION)[1]

    for t, pr, pc in zip(TIMEPOINTS_MIN, raw_p, corrected):
        if not np.isnan(pr):
            print(f'{label} minute {t}: p_raw={pr:.4f}, p_{CORRECTION}={pc:.4f}')
    return dict(zip(TIMEPOINTS_MIN, corrected))


# ── group summary figure ──────────────────────────────────────────────────────

def create_summary_plot(all_cum_licks_raw):
    """Plot mean +/- SEM cumulative licks across mice, control vs. opto, as % of each mouse's
    control licks at the last sample (minute 20), with corrected per-timepoint p-values."""

    # all curves already clipped to MAX_SAMPLES in analyze_day; trim all to the shortest one
    min_c = min(len(p[0]) for p in all_cum_licks_raw)
    min_o = min(len(p[1]) for p in all_cum_licks_raw)

    ctrl_raw = np.array([p[0][:min_c] for p in all_cum_licks_raw])
    opto_raw = np.array([p[1][:min_o] for p in all_cum_licks_raw])

    # normalise by each mouse's ctrl licks at minute 20 (last sample)
    ctrl_at_20 = ctrl_raw[:, -1].copy()
    ctrl_at_20[ctrl_at_20 == 0] = 1
    ctrl_norm = (ctrl_raw / ctrl_at_20[:, None]) * 100
    opto_norm = (opto_raw / ctrl_at_20[:, None]) * 100

    def _stats(arr):
        return arr.mean(0), arr.std(0) / np.sqrt(len(arr))

    mc_n, sc_n = _stats(ctrl_norm); mo_n, so_n = _stats(opto_norm)

    # downsample all mean/sem arrays for plotting
    mc_n_ds, sc_n_ds = ds(mc_n), ds(sc_n)
    mo_n_ds, so_n_ds = ds(mo_n), ds(so_n)

    # t-tests at fixed timepoints (on full-resolution data), corrected across timepoints
    ttest_norm = timepoint_ttests(ctrl_norm, opto_norm, 'normalized')

    fig, ax = plt.subplots(figsize=(6, 5))
    fig.suptitle(f'Summary — water free consumption, normalized\n'
                 f'one-tailed paired t-tests, {CORRECTION}-corrected across timepoints', fontsize=12)

    _plot_cumulative_group(ax, mc_n_ds, sc_n_ds, mo_n_ds, so_n_ds,
                           ylabel='% of control\nLick count')
    ax.axhline(100, color='gray', linestyle='--', linewidth=0.8)
    _annotate_ttests(ax, ctrl_norm, opto_norm, ttest_norm)

    plt.tight_layout()
    plt.savefig(join(FIG_PATH, 'water_free_consumption_summary.jpg'), bbox_inches='tight')
    plt.close()


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    all_cum_licks_raw = []

    for mouse_name, info in WATER_MICE.items():
        cum_c = analyze_day(mouse_name, info['control'], BASE_PATH)
        cum_o = analyze_day(mouse_name, info['opto'], BASE_PATH)
        all_cum_licks_raw.append((cum_c, cum_o))
        print(f'Finished {mouse_name}')

    create_summary_plot(all_cum_licks_raw)
    print('Done.')


if __name__ == '__main__':
    main()
