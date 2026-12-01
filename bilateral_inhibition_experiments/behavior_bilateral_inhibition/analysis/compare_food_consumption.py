import numpy as np
from os.path import join
from scipy.stats import ttest_rel
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
matplotlib.rcParams['svg.fonttype'] = 'none'

from core.configurations import *
from core.mouse import Mouse

DAYS = 'food_days'
FIG_PATH = join(BASE_PATH, 'figures', 'food_opto')

PELLET_WEIGHT_MG = 14
PELLET_WEIGHT_G = PELLET_WEIGHT_MG / 1000


def analyse_days(mouse):
    control_data = mouse.days[0].day_data()['trials_type']
    opto_data = mouse.days[1].day_data()['trials_type']

    control_consumption = len(np.where(np.array(control_data) == ATE)[0])
    opto_consumption = len(np.where(np.array(opto_data) == ATE)[0])

    control_consumption_g = control_consumption * PELLET_WEIGHT_G
    opto_consumption_g = opto_consumption * PELLET_WEIGHT_G

    print(f'{mouse.name} - control: {control_consumption_g:.2f} g')
    return [control_consumption_g, opto_consumption_g]


def summary(all_mice_raw):
    """Compare control vs. opto food consumption (grams) across all mice.

    Runs a one-tailed paired t-test (control vs. opto) and saves a bar
    plot with per-mouse lines overlaid.
    """
    x_labels = ['control', 'opto']

    plt.figure(figsize=(10, 14))
    plt.suptitle('All mice - food opto', fontsize=16)

    mean_per_day = [np.mean([m[d] for m in all_mice_raw]) for d in range(2)]
    sem_per_day = [np.std([m[d] for m in all_mice_raw]) / np.sqrt(len(all_mice_raw)) for d in range(2)]
    ttest_raw = round(ttest_rel([m[0] for m in all_mice_raw], [m[1] for m in all_mice_raw])[1] / 2, 3)

    ax1 = plt.subplot(1, 1, 1)
    plt.title(f'food consumption: p={ttest_raw}', fontsize=14)
    plt.bar(x_labels, mean_per_day, color=['gray', 'darkred'],
            yerr=sem_per_day, capsize=8, error_kw={'linewidth': 2, 'ecolor': 'black'})
    for m in all_mice_raw:
        plt.plot(x_labels, m, color='black', alpha=0.5)
    plt.ylabel('Food consumed (g)')
    ax1.yaxis.set_major_locator(MultipleLocator(0.5))

    plt.tight_layout()
    plt.savefig(join(FIG_PATH, 'final_food_opto_consumption.jpg'))
    plt.savefig(join(FIG_PATH, 'final_food_opto_consumption.svg'))
    plt.close()


def main():
    all_mice_consumption = []
    for mouse_dict in ALL_MICE:
        if DAYS not in mouse_dict.keys():
            continue
        mouse = Mouse(mouse_dict, mouse_dict[DAYS])
        all_mice_consumption.append(analyse_days(mouse))
    summary(all_mice_consumption)


if '__main__' == __name__:
    main()