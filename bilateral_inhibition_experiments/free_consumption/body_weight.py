import numpy as np
from os.path import join
from scipy.stats import ttest_rel
import matplotlib.pyplot as plt
plt.rcParams['svg.fonttype'] = 'none'

from configurations import *

FIG_PATH = join(MAIN_FIG_PATH, 'bw')


def summary(all_mice_bw, reward_type):
    """Plot control vs. opto body weight (%) across all mice for one
    reward_type ('water' or 'food'). Runs a paired t-test (control vs. opto)
    and saves a bar plot with per-mouse lines overlaid.
    """
    x_labels = ['control', 'opto']
    control_mice = [m[0] for m in all_mice_bw]
    opto_mice = [m[1] for m in all_mice_bw]
    sem_per_day = [np.std([m[d] for m in all_mice_bw]) / np.sqrt(len(all_mice_bw)) for d in range(2)]
    ttest = round(ttest_rel(control_mice, opto_mice)[1], 3)

    plt.figure(figsize=(10, 10))
    plt.suptitle(f'All mice free consumption - {reward_type}, {ttest}', fontsize=16)

    plt.bar(x_labels, [np.mean(control_mice), np.mean(opto_mice)], color=['gray', 'darkred'],
            yerr=sem_per_day, capsize=8, error_kw={'linewidth': 2, 'ecolor': 'black'})
    for m in all_mice_bw:
        plt.plot(x_labels, m, color='black', alpha=0.5)
    plt.ylabel('%Body weight')

    plt.tight_layout()
    plt.savefig(join(FIG_PATH, f'bw_{reward_type}_free_consumption.jpg'))
    plt.savefig(join(FIG_PATH, f'bw_{reward_type}_free_consumption.svg'))
    plt.close()


def main():
    """Run the body-weight comparison separately for water mice and food mice."""
    for reward_type, dict_bw in [['water', WATER_MICE], ['food', FOOD_MICE]]:
        all_mice_bw = []
        for mouse_dict in dict_bw.keys():
            all_mice_bw.append(dict_bw[mouse_dict]['BW'])
        summary(all_mice_bw, reward_type)


if '__main__' == __name__:
    main()
