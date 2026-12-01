import numpy as np
from os.path import join
from scipy.stats import ttest_rel
import matplotlib.pyplot as plt
plt.rcParams['svg.fonttype'] = 'none'

from core.configurations import *

FIG_PATH = join(BASE_PATH, 'figures', 'BW')


def summary(all_mice_bw, reward_type):
    """Compare control vs. opto body weight (%) across all mice.

    Runs a paired t-test (control vs. opto) and saves a bar plot with
    per-mouse lines overlaid, for the given reward_type ('food_days' or
    'water_days').
    """
    x_labels = ['control', 'opto']
    control_mice = [m[0] for m in all_mice_bw]
    opto_mice = [m[1] for m in all_mice_bw]
    sem_per_group = [np.std([m[d] for m in all_mice_bw]) / np.sqrt(len(all_mice_bw)) for d in range(2)]
    ttest = round(ttest_rel(control_mice, opto_mice)[1], 3)

    plt.figure(figsize=(10, 10))
    plt.suptitle(f'All mice - {reward_type}, {ttest}', fontsize=16)

    plt.bar(x_labels, [np.mean(control_mice), np.mean(opto_mice)], color=['gray', 'darkred'],
            yerr=sem_per_group, capsize=8, error_kw={'linewidth': 2, 'ecolor': 'black'})
    for m in all_mice_bw:
        plt.plot(x_labels, m, color='black', alpha=0.5)
    plt.ylabel('%Body weight')

    plt.tight_layout()
    plt.savefig(join(FIG_PATH, f'bw_{reward_type}.jpg'))
    plt.savefig(join(FIG_PATH, f'bw_{reward_type}.svg'))
    plt.close()


def main():
    for reward_type in ['food_days', 'water_days']:
        all_mice_bw = []
        for mouse_dict in ALL_MICE:
            if reward_type in mouse_dict.keys():
                all_mice_bw.append(mouse_dict[reward_type + '_weight'])
        summary(all_mice_bw, reward_type)


if '__main__' == __name__:
    main()
