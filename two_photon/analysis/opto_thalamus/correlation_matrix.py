"""Stability of the correlation structure under the light, the control day against the opto day.

The cells of a day are correlated with each other before the light and under it, and the two
correlation matrices are compared.
"""
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from os.path import join
from scipy.stats import pearsonr, ttest_rel
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import squareform

from core.config import *
from core.mouse import Mouse
from core.experiment_constants import ExperimentConstants

plt.rcParams['svg.fonttype'] = 'none'

MICE = OPTO_MICE
REWARDS = ('water', 'food')

PATH = join(RESULTS_PATH, 'opto_thalamus', 'correlation_matrix')
DAY_LABELS = ['control', 'opto']
DAY_COLORS = ['steelblue', 'tomato']

# Single mouse example
EXAMPLE_MOUSE = MOUSE_YP83
EXAMPLE_REWARD = 'water'
PERIOD_LABELS = ['baseline', 'test']
LINKAGE_METHOD = 'average'  # clustering of the control baseline that orders the cells
COLOR_LIMIT = 0.2  # the colour scale is clipped at -0.2 and 0.2
TICKS_EVERY = 50


class CorrelationMatrix(ExperimentConstants):
    """Stability of the correlation structure of one mouse, one value per day."""

    def __init__(self, mouse, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.mouse = mouse
        self.days = [day for day in mouse.days if day.name[-1] != 'b']

    def upper_triangle(self, corr_matrix):
        """The correlation matrix above its diagonal, flattened."""
        mask = np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
        return corr_matrix.values[mask]

    def triangle_stability(self, bl_matrix, test_matrix):
        """Correlation between the two matrices: high when the structure is preserved."""
        return pearsonr(self.upper_triangle(bl_matrix), self.upper_triangle(test_matrix))[0]

    def compute_corr_matrices(self, day):
        """The correlation between the cells of one day, before the light and under it."""
        day_data = day.load_data_dict()
        cells = day_data['cells']
        opto_timing = np.where(day_data['cues'] == day.opto_trigger_signal)[0]

        cells_bl = pd.DataFrame([np.concatenate(cell[:opto_timing[0]]) for cell in cells]).T
        cells_test = pd.DataFrame(
            [np.concatenate(cell[opto_timing[0]:opto_timing[-1]]) for cell in cells]).T

        corr_bl = pd.DataFrame(np.corrcoef(cells_bl.values, rowvar=False),
                               index=cells_bl.columns, columns=cells_bl.columns)
        corr_test = pd.DataFrame(np.corrcoef(cells_test.values, rowvar=False),
                                 index=cells_test.columns, columns=cells_test.columns)
        return corr_bl, corr_test

    def run(self):
        """The stability of the second control day and of the opto day."""
        control_r = self.triangle_stability(*self.compute_corr_matrices(self.days[1]))
        opto_r = self.triangle_stability(*self.compute_corr_matrices(self.days[2]))
        return control_r, opto_r


def sig_label(p):
    """The significance of a p value, as it is written on the bracket."""
    if p < 0.001:
        return '***'
    if p < 0.01:
        return '**'
    if p < 0.05:
        return '*'
    return 'n.s.'


def summary(control_r, opto_r, reward):
    """The stability of both days over the mice, with the mice over it and the test on a bracket."""
    control_r = np.array(control_r)
    opto_r = np.array(opto_r)
    n = len(control_r)
    p_val = ttest_rel(control_r, opto_r)[1]

    means = [control_r.mean(), opto_r.mean()]
    sems = [control_r.std() / np.sqrt(n), opto_r.std() / np.sqrt(n)]
    x = np.array([0, 1])

    fig, ax = plt.subplots(figsize=(5, 5))
    fig.suptitle(f'Correlation structure stability - {reward}')
    ax.bar(x, means, width=0.5, yerr=sems, color=DAY_COLORS,
           error_kw={'elinewidth': 1.5, 'capsize': 5, 'capthick': 1.5, 'ecolor': 'black'})

    rng = np.random.default_rng(seed=0)
    jitter = rng.uniform(-0.05, 0.05, n)
    ax.scatter(np.zeros(n) + jitter, control_r, color=DAY_COLORS[0], zorder=3, s=30)
    ax.scatter(np.ones(n) + jitter, opto_r, color=DAY_COLORS[1], zorder=3, s=30)
    for mouse in range(n):
        ax.plot([jitter[mouse], 1 + jitter[mouse]], [control_r[mouse], opto_r[mouse]],
                color='gray', linewidth=0.8)

    y_max = max(control_r.max(), opto_r.max())
    bracket_y = y_max + 0.06
    ax.plot([0, 0, 1, 1], [bracket_y, bracket_y + 0.02, bracket_y + 0.02, bracket_y],
            color='black', linewidth=1)
    ax.text(0.5, bracket_y + 0.025, f'{sig_label(p_val)} (p={p_val:.3f})',
            ha='center', va='bottom', fontsize=10)

    ax.set_xticks(x)
    ax.set_xticklabels(DAY_LABELS)
    ax.set_ylabel('Pearson r  (baseline vs test correlation structure)')
    ax.set_ylim(0, max(1.0, bracket_y + 0.1))
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    plt.tight_layout()
    plt.savefig(join(PATH, f'summary_{reward}_pearson_stability.jpg'))
    plt.close()


def cell_order(corr_matrix):
    """The order of the cells by hierarchical clustering, with 1 - correlation as the distance."""
    distance = 1 - corr_matrix.values
    np.fill_diagonal(distance, 0)
    return leaves_list(linkage(squareform(distance, checks=False), method=LINKAGE_METHOD))


def summary_values(corr_matrix):
    """The mean correlation above the diagonal, and the mean of its absolute value."""
    mask = np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
    upper = corr_matrix.values[mask]
    return np.nanmean(upper), np.nanmean(np.abs(upper))


def plot_example():
    """The four correlation matrices of the example mouse (control/opto, baseline/test), all in the
    cell order of the control baseline, as heatmaps saved as one jpg."""
    mouse = Mouse(EXAMPLE_MOUSE, EXAMPLE_MOUSE[f'opto_{EXAMPLE_REWARD}_days'],
                  EXAMPLE_MOUSE[f'opto_{EXAMPLE_REWARD}_week'])
    corr = CorrelationMatrix(mouse)
    matrices = {(day_label, period): matrix
                for day_label, day in zip(DAY_LABELS, [corr.days[1], corr.days[2]])
                for period, matrix in zip(PERIOD_LABELS, corr.compute_corr_matrices(day))}
    order = cell_order(matrices[('control', 'baseline')])

    fig, axes = plt.subplots(len(DAY_LABELS), len(PERIOD_LABELS), figsize=(20, 15))
    for ax, ((day_label, period), matrix) in zip(axes.flat, matrices.items()):
        matrix = matrix.iloc[order, order]
        mean_corr, abs_corr = summary_values(matrix)
        sns.heatmap(matrix.values, cmap='coolwarm', vmin=-COLOR_LIMIT, vmax=COLOR_LIMIT, ax=ax,
                    xticklabels=TICKS_EVERY, yticklabels=TICKS_EVERY, square=True)
        ax.set_title(f'{day_label} - {period}: mean corr: {round(mean_corr, 3)}, abs corr: {round(abs_corr, 3)}')
    plt.savefig(join(PATH, f'example_{mouse.name}_{EXAMPLE_REWARD}_correlation_matrices.jpg'))
    plt.close(fig)
    print(f'finished example {mouse.name}')


def main():
    """Stability of every opto mouse, for both rewards, and the single mouse example."""
    plot_example()
    for reward in REWARDS:
        week = f'opto_{reward}_week'
        days = f'opto_{reward}_days'
        control_list, opto_list = [], []
        for mouse_dict in MICE:
            if week in mouse_dict.keys():
                mouse = Mouse(mouse_dict, mouse_dict[days], mouse_dict[week])
                control_r, opto_r = CorrelationMatrix(mouse).run()
                control_list.append(control_r)
                opto_list.append(opto_r)
        summary(control_list, opto_list, reward)


if __name__ == '__main__':
    main()