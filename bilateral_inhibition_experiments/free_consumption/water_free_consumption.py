import numpy as np
from scipy import io
from os import listdir
from os.path import join
from scipy.stats import ttest_rel
from matplotlib import pyplot as plt
import matplotlib
matplotlib.rcParams['svg.fonttype'] = 'none'

from configurations import *
FIG_PATH = join(MAIN_FIG_PATH, 'water_free_consumption')

REWARD_UL = 5  # water delivered with each reward
UL_PER_ML = 1000


def count_rewards(data, n_cues):
    """Count reward deliveries (behavioral code 23) across all trials.
    Reorganizes the raw MonkeyLogic trial structs to get there."""
    codes_l = []
    for trial in range(1, n_cues):
        behavioral_codes = data[f'Trial{trial}']['BehavioralCodes'][0][0][0][0][1]
        codes_l.extend(np.hstack(behavioral_codes))
    n_rewards = len(np.where(np.array(codes_l) == 23)[0])
    return n_rewards


def analyze_day(mouse, day, base_path):
    day_dir = join(base_path, mouse, day)
    mat_path = [join(day_dir, f) for f in listdir(day_dir) if f.endswith('.mat')][0]
    mat_data = io.loadmat(mat_path)
    n_trials = len(mat_data['TrialRecord'][0][0][7][0])
    n_rewards = count_rewards(mat_data, n_trials)
    return n_rewards


def summary_barplot(all_control, all_opto, mouse_names):
    """
    Barplot of water consumed (rewards) for control vs opto.
    all_control / all_opto: list of n_rewards per mouse.
    """
    # Rewards: total session count
    control_rewards = [m * REWARD_UL / UL_PER_ML for m in all_control]
    opto_rewards    = [m * REWARD_UL / UL_PER_ML for m in all_opto]

    ttest_rewards = round(ttest_rel(control_rewards, opto_rewards)[1] / 2, 3)  # one-tailed

    fig, ax = plt.subplots(figsize=(5, 6))
    fig.suptitle(f'Water free consumption', fontsize=14)

    mean_c = np.mean(control_rewards)
    sem_c  = np.std(control_rewards) / np.sqrt(len(control_rewards))
    mean_o = np.mean(opto_rewards)
    sem_o  = np.std(opto_rewards) / np.sqrt(len(opto_rewards))

    ax.bar([0, 1], [mean_c, mean_o], color=['darkgray', 'darkred'], width=0.5, zorder=2)
    ax.errorbar([0, 1], [mean_c, mean_o], yerr=[sem_c, sem_o],
                fmt='none', color='black', capsize=5, linewidth=1.5, zorder=3)

    for c, o in zip(control_rewards, opto_rewards):
        ax.plot([0, 1], [c, o], color='black', alpha=0.4, linewidth=0.8, zorder=4)
        ax.scatter([0, 1], [c, o], color='black', s=20, zorder=5)

    ax.set_xticks([0, 1])
    ax.set_xticklabels(['control', 'opto'], fontsize=12)
    ax.set_ylabel('Water consumed (ml)', fontsize=12)
    ax.set_title(f'p={ttest_rewards}', fontsize=12)
    ax.spines[['top', 'right']].set_visible(False)

    plt.tight_layout()
    plt.savefig(join(FIG_PATH, 'summary_water_barplot.jpg'))
    plt.savefig(join(FIG_PATH, 'summary_water_barplot.svg'))
    plt.close()
    print('Barplot saved.')


def main():
    all_control = []
    all_opto = []

    for mouse_name in WATER_MICE.keys():
        info = WATER_MICE[mouse_name]
        control = analyze_day(mouse_name, info['control'], BASE_PATH)
        opto = analyze_day(mouse_name, info['opto'], BASE_PATH)
        all_control.append(control)
        all_opto.append(opto)
        print(f'finished {mouse_name}')

    summary_barplot(all_control, all_opto, list(WATER_MICE.keys()))


if '__main__' == __name__:
    main()
