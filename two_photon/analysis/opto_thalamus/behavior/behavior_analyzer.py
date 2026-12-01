"""Shared helper of the opto behaviour scripts: the normalized summary figure."""
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import ttest_rel

NORMALIZED_LABELS = ['control', 'opto']


def summary_normalized(measures, titles, grid, suptitle, file_path):
    """Every measure of the control and the opto day as a ratio of the second control day."""
    x_pos = [0, 1]

    plt.figure(figsize=(15, 7))
    plt.suptitle(suptitle)

    for i, data in enumerate(measures):
        control_day = [mouse[0] / mouse[1] for mouse in data]
        opto_day = [mouse[2] / mouse[1] for mouse in data]
        ttest = round(ttest_rel(control_day, opto_day)[1], 3)

        means = [np.mean(control_day), np.mean(opto_day)]
        sems = [np.std(control_day) / np.sqrt(len(control_day)),
                np.std(opto_day) / np.sqrt(len(opto_day))]

        plt.subplot(grid[0], grid[1], i + 1)
        plt.title(f'{titles[i]}: {ttest}')
        plt.bar(x_pos, means, color=['gray', 'darkred'])
        plt.errorbar(x_pos, means, yerr=sems, fmt='none',
                     color='black', capsize=6, capthick=2, elinewidth=2, zorder=3)
        for mouse in range(len(data)):
            plt.plot(x_pos, [control_day[mouse], opto_day[mouse]], color='black')

        plt.xticks(x_pos, NORMALIZED_LABELS)

    plt.tight_layout()
    plt.savefig(file_path)
    plt.close()
