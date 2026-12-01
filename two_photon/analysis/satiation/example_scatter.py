"""Example scatter for the satiation slope/corr analysis.

For one example mouse, plots every cell's mean response at the start of day 1
against the end of day 1 (start of day 1b for food), and against the start of
day 2, with the linear fit, slope and correlation.
"""
import numpy as np
from os.path import join
import matplotlib.pyplot as plt

from core.config import *
from core.mouse import Mouse
from analysis.satiation.behavior_normalized.satiation_analyzer import N_TRIALS

plt.rcParams['svg.fonttype'] = 'none'

PATH = join(RESULTS_PATH, 'satiation', 'slope_corr')

EXAMPLE_MOUSE = MOUSE_YP84
REWARD = 'food'


def get_responses(mouse, reward, n_trials=N_TRIALS):
    """Per-cell mean responses: start day 1, end day 1 (day 1b start for food), start day 2."""
    dict_responses = np.load(
        join(mouse.week.data_dir_path, 'dict_mean_responses_per_trial.npy'), allow_pickle=True)[()]

    responses_day1 = dict_responses['day1_reward']
    responses_day2 = dict_responses['day2_reward']

    start_day1 = np.array([np.mean(responses_day1[c][:n_trials]) for c in range(len(responses_day1))])
    start_day2 = np.array([np.mean(responses_day2[c][:n_trials]) for c in range(len(responses_day2))])

    if reward == 'water':
        end_day1 = np.array([np.mean(responses_day1[c][-n_trials:]) for c in range(len(responses_day1))])
    else:
        day1b = dict_responses['day1b_reward']
        end_day1 = np.array([np.mean(day1b[c][:n_trials]) for c in range(len(day1b))])

    return start_day1, end_day1, start_day2


def plot_example_scatter(mouse, reward):
    """Two scatter panels: same day, and start of two days."""
    start_day1, end_day1, start_day2 = get_responses(mouse, reward)
    color = 'steelblue' if reward == 'water' else 'darkorange'

    panels = [
        ('Same day', end_day1, 'End day 1' if reward == 'water' else 'Start day 1b'),
        ('Start 2 days', start_day2, 'Start day 2'),
    ]

    all_vals = np.concatenate([start_day1, end_day1, start_day2])
    max_abs = np.max(np.abs(all_vals))
    lims = [-max_abs, max_abs]

    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    fig.suptitle(f'{mouse.name} - {reward}', size=18)

    for ax, (title, y, ylabel) in zip(axes, panels):
        slope, intercept = np.polyfit(start_day1, y, 1)
        corr = np.corrcoef(start_day1, y)[0, 1]

        ax.axhline(0, color='black', lw=0.5, zorder=0)
        ax.axvline(0, color='black', lw=0.5, zorder=0)
        ax.scatter(start_day1, y, s=15, color=color, alpha=0.7)
        x_fit = np.array(lims)
        ax.plot(x_fit, slope * x_fit + intercept, color='black', lw=1.5)
        ax.plot(lims, lims, color='gray', ls='--', lw=1)

        ax.set_xlim(lims)
        ax.set_ylim(lims)
        ax.set_aspect('equal')
        ax.set_title(f'{title}\nr={corr:.2f}, slope={slope:.2f}', fontsize=14)
        ax.set_xlabel('Start day 1', fontsize=13)
        ax.set_ylabel(ylabel, fontsize=13)

    plt.tight_layout()
    plt.savefig(join(PATH, f'corr_slope_{mouse.name}_{reward}.jpg'))
    plt.savefig(join(PATH, f'corr_slope_{mouse.name}_{reward}.svg'))
    plt.close()


def main():
    """Plot the example scatter of EXAMPLE_MOUSE for REWARD."""
    days = f'opto_{REWARD}_days'
    week = f'opto_{REWARD}_week'
    if week in EXAMPLE_MOUSE.keys():
        mouse = Mouse(EXAMPLE_MOUSE, EXAMPLE_MOUSE[days], EXAMPLE_MOUSE[week])
        plot_example_scatter(mouse, REWARD)


if __name__ == '__main__':
    main()