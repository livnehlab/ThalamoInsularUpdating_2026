import numpy as np
from os.path import join
import matplotlib.pyplot as plt
from scipy.stats import ttest_rel
plt.rcParams['svg.fonttype'] = 'none'

from configurations import *
FIG_PATH = join(MAIN_FIG_PATH, 'food_free_consumption')


def change_in_consumption(values):
    """Convert raw remaining-food measurements into cumulative amount eaten
    (baseline minus each later measurement), dropping any None entries."""
    baseline = values[0]
    consumed = [baseline - v for v in values if v is not None]
    return consumed


def summary_barplot_last_measurement(all_values, mouse_names):
    """
    Barplot of the last available measurement (change_in_consumption) for each
    mouse, control vs. opto, with a paired one-tailed t-test.
    """
    paired_control = []
    paired_opto = []

    for mouse, values in zip(mouse_names, all_values):
        # values[0] and values[1] are already change_in_consumption lists
        # (None values already dropped). Last element = last available measurement.
        paired_control.append(values[0][-1])
        paired_opto.append(values[1][-1])

    ttest = round(ttest_rel(paired_control, paired_opto)[1] / 2, 3)
    n_paired = len(paired_control)

    mean_c = np.mean(paired_control)
    sem_c  = np.std(paired_control) / np.sqrt(len(paired_control))
    mean_o = np.mean(paired_opto)
    sem_o  = np.std(paired_opto) / np.sqrt(len(paired_opto))

    fig, ax = plt.subplots(figsize=(6, 7))
    fig.suptitle(
        f'Last measurement summary\np={ttest} (paired t-test, n={n_paired} pairs)',
        fontsize=14
    )

    x = [0, 1]
    ax.bar(x, [mean_c, mean_o],
           color=['darkgray', 'darkred'],
           width=0.5,
           zorder=2)
    ax.errorbar(x, [mean_c, mean_o],
                yerr=[sem_c, sem_o],
                fmt='none', color='black', capsize=5, linewidth=1.5, zorder=3)

    # Individual data points connected by lines
    for lc, lo in zip(paired_control, paired_opto):
        ax.plot(x, [lc, lo], color='black', alpha=0.4, linewidth=0.8, zorder=4)
        ax.scatter(x, [lc, lo], color='black', s=20, zorder=5)

    ax.set_xticks(x)
    ax.set_xticklabels(['control', 'opto'], fontsize=13)
    ax.set_ylabel('Food consumed – change from baseline (g)', fontsize=12)
    ax.spines[['top', 'right']].set_visible(False)

    plt.tight_layout()
    plt.savefig(join(FIG_PATH, 'summary_last_measurement_barplot.jpg'), dpi=150)
    plt.savefig(join(FIG_PATH, 'summary_last_measurement_barplot.svg'), dpi=150)
    plt.close()
    print(f'Last-measurement barplot saved. p={ttest}, n_paired={n_paired}')


def main():
    """Compute cumulative food consumption per mouse and plot the
    last-measurement barplot."""
    all_values = []
    mouse_names = list(FOOD_MICE.keys())

    for mouse in mouse_names:
        mouse_dict = FOOD_MICE[mouse]
        control_values = change_in_consumption(mouse_dict['control'])
        opto_values = change_in_consumption(mouse_dict['opto'])
        all_values.append([control_values, opto_values])
        print(f'finished {mouse}')

    summary_barplot_last_measurement(all_values, mouse_names)


if '__main__' == __name__:
    main()
