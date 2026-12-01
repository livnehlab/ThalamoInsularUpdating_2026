import numpy as np
import pandas as pd
import seaborn as sns
from os.path import join
from scipy.stats import ttest_rel

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm

from core.configurations import *
from core.mouse import Mouse

DAYS = 'water_days'
FIG_PATH = join(BASE_PATH, 'figures', 'water_opto')


def visualize_two_lick_rasters(mouse_name, day1, day2, days_length):
    colors = ["white", "blue", "black"]
    titles = ['control', 'opto']
    cmap = ListedColormap(colors)
    bounds = np.arange(-0.5, 3.5, 1)
    norm = BoundaryNorm(bounds, cmap.N)

    plt.figure(figsize=(20, 15))
    plt.suptitle(f'{mouse_name} - water trials', fontsize=16)

    for i, day_data in enumerate([day1, day2]):
        relevant_trials = np.where(day_data['cues'] == WATER_SIGNAL)[0]
        data_df = pd.DataFrame([day_data['licks_water'][t] for t in relevant_trials])
        start_light = [i for i, t in enumerate(relevant_trials) if sum(day_data['led'][t]) > 0][0]

        plt.subplot(1, 2, i + 1)
        plt.title(f'{titles[i]}, length: {days_length[i]}')
        sns.heatmap(data_df, cmap=cmap, norm=norm, cbar=False)
        plt.axhline(y=start_light, color='darkgreen', linewidth=2)
        plt.axvline(x=FRAME_RATE * 2, color='black', linestyle='--')
        plt.axvline(x=FRAME_RATE * 4, color='black', linestyle='--')

    plt.savefig(join(FIG_PATH, 'rasters', f'{mouse_name}_water_opto.jpg'))
    plt.close()


def analyze_single_day(day_dict):
    """Count drank water trials: trials with any lick in the 0-2s window
    from cue offset (computed from the raw licks, not from trials_type)."""
    water_trials = np.where(day_dict['cues'] == WATER_SIGNAL)[0]
    drank_trials = []
    for trial in water_trials:
        licking_window = day_dict['licks_water'][trial][FRAME_RATE * 4: FRAME_RATE * 6]
        if sum(licking_window) > 0:
            drank_trials.append(trial)
    return len(drank_trials)


def analyse_days(mouse):
    control_data = mouse.days[0].day_data()
    opto_data = mouse.days[1].day_data()

    control_consumption = analyze_single_day(control_data)
    opto_consumption = analyze_single_day(opto_data)
    visualize_two_lick_rasters(mouse.name, control_data, opto_data, [control_consumption, opto_consumption])
    return [control_consumption, opto_consumption]


def summary(all_mice_raw):
    """Compare control vs. opto water consumption (drank trial count) across all mice.

    Runs a one-tailed paired t-test (control vs. opto) and saves a bar
    plot with per-mouse lines overlaid.
    """
    x_labels = ['control', 'opto']

    plt.figure(figsize=(10, 14))
    plt.suptitle('All mice - water opto', fontsize=16)

    mean_per_day = [np.mean([m[d] for m in all_mice_raw]) for d in range(2)]
    sem_per_day = [np.std([m[d] for m in all_mice_raw]) / np.sqrt(len(all_mice_raw)) for d in range(2)]
    ttest_raw = round(ttest_rel([m[0] for m in all_mice_raw], [m[1] for m in all_mice_raw])[1] / 2, 3)

    plt.title(f'water consumption: p={ttest_raw}', fontsize=14)
    plt.bar(x_labels, mean_per_day, color=['gray', 'darkred'],
            yerr=sem_per_day, capsize=8, error_kw={'linewidth': 2, 'ecolor': 'black'})
    for m in all_mice_raw:
        plt.plot(x_labels, m, color='black', alpha=0.5)
    plt.ylabel('Drank trials')

    plt.tight_layout()
    plt.savefig(join(FIG_PATH, 'all_trials_water_opto_consumption_summary.jpg'))
    plt.savefig(join(FIG_PATH, 'all_trials_water_opto_consumption_summary.svg'))
    plt.close()


def main():
    all_mice_consumption = []
    for mouse_dict in ALL_MICE:
        mouse = Mouse(mouse_dict, mouse_dict[DAYS])
        all_mice_consumption.append(analyse_days(mouse))
    summary(all_mice_consumption)


if '__main__' == __name__:
    main()