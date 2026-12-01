"""Estimate the intrinsic dimension of the control-day and opto-day manifolds.

For every mouse of the water and food consumption experiments with optogenetic
inhibition, takes the data after the first reduction step of
opto_days_processing (Laplacian eigenmaps to 20 dimensions) and estimates its
intrinsic dimension with the two-nearest-neighbour estimator. Plots the control
and opto days side by side, one panel per reward.
"""
import os
import numpy as np
from os.path import join, basename
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from scipy.spatial.distance import pdist, squareform
from sklearn.linear_model import LinearRegression

from core.config import *

MICE = OPTO_MICE
REWARDS = ['water', 'food']
CONDITIONS = ['control', 'opto']

DATA_PATH = join(MANIFOLD_PATH, 'opto')
SAVE_PATH = join(RESULTS_PATH, 'opto_thalamus', 'manifold', 'dimensions_estimation')


def get_intrinsic_dimension(mat, percentile=0.96):
    """Two-nearest-neighbour intrinsic dimension of mat (features x time points).

    The time points with the largest ratios, above percentile, are left out of the fit.
    """
    print(f'  Estimating ID for matrix {mat.shape[0]}x{mat.shape[1]}, exclusion_factor={percentile:.3f}')

    distances = pdist(np.transpose(mat), metric='euclidean')
    distance_matrix = squareform(distances)

    def two_nn(vec):
        """Ratio of the second to the first nearest-neighbour distance."""
        order = np.argsort(vec)
        nn1 = vec[order[1]]
        nn2 = vec[order[2]]
        return nn2 / nn1

    all_two_nns = np.apply_along_axis(two_nn, axis=1, arr=distance_matrix)
    sorted_two_nns = np.sort(all_two_nns)
    n_use = int(np.floor(len(sorted_two_nns) * percentile))
    eff = np.arange(n_use)

    linreg_x = np.log(sorted_two_nns[:n_use]).reshape(-1, 1)
    linreg_y = (-np.log(1 - eff / n_use)).reshape(-1, 1)

    lm = LinearRegression().fit(linreg_x, linreg_y)
    return float(lm.coef_[0, 0])


def load_reduced(mouse_name, condition, reward):
    """Data of one manifold after the first reduction step (lem_1), or None if it is missing."""
    dataset_name = f'{mouse_name}_{condition}_{reward}'
    path = join(DATA_PATH, dataset_name, 'lem_1.npy')
    if not os.path.exists(path):
        print(f'  [SKIP] not found: {path}')
        return None
    return np.load(path, allow_pickle=True)


def estimate_all():
    """Dimension estimates as results[reward][condition], one per mouse."""
    results = {r: {c: [] for c in CONDITIONS} for r in REWARDS}

    for reward in REWARDS:
        for condition in CONDITIONS:
            print(f'\n{condition.upper()} / {reward.upper()}')
            for mouse_dict in MICE:
                mouse = basename(mouse_dict['path'])
                mat = load_reduced(mouse, condition, reward)
                if mat is None:
                    continue
                dim = get_intrinsic_dimension(mat)
                print(f'  {mouse}: ID = {dim:.2f}')
                results[reward][condition].append(dim)

    return results


def plot_dimensions(results):
    """Bar plot of the dimension of each condition, one panel per reward, with SEM and single mice."""
    fig, axes = plt.subplots(1, len(REWARDS), figsize=(6, 4.5), sharey=True)
    fig.patch.set_facecolor('#FAFAF8')

    colors = {'control': '#4C72B0', 'opto': '#DD8452'}
    bar_w = 0.45
    x_pos = {'control': 0, 'opto': 1}

    for ax, reward in zip(axes, REWARDS):
        ax.set_facecolor('#FAFAF8')

        for condition in CONDITIONS:
            vals = results[reward][condition]
            if not vals:
                continue
            vals = np.array(vals)
            mean = vals.mean()
            sem = vals.std() / np.sqrt(len(vals))
            x = x_pos[condition]

            ax.bar(x, mean, bar_w,
                   color=colors[condition],
                   edgecolor='white',
                   linewidth=0.8,
                   zorder=3,
                   label=condition.capitalize())

            ax.errorbar(x, mean, yerr=sem,
                        fmt='none',
                        color='#333333',
                        capsize=4,
                        capthick=1.2,
                        linewidth=1.2,
                        zorder=4)

            jitter = np.random.default_rng(42).uniform(-0.07, 0.07, len(vals))
            ax.scatter(x + jitter, vals,
                       s=24, color='white',
                       edgecolors=colors[condition],
                       linewidths=0.8,
                       zorder=5)

        ax.set_title(reward.capitalize(), fontsize=11, fontweight='bold', pad=8, color='#1a1a1a')
        ax.set_xticks([0, 1])
        ax.set_xticklabels(['Control', 'Opto'], fontsize=10)
        ax.set_xlim(-0.55, 1.55)
        ax.tick_params(axis='y', labelsize=9)
        ax.yaxis.set_minor_locator(ticker.AutoMinorLocator(2))
        ax.grid(axis='y', which='major', color='#DDDDDD', linewidth=0.6, zorder=0)
        ax.spines[['top', 'right']].set_visible(False)
        ax.spines[['left', 'bottom']].set_color('#AAAAAA')

    axes[0].set_ylabel('Intrinsic Dimensionality', fontsize=10, color='#1a1a1a')

    fig.suptitle('Neural Manifold Dimensionality\nControl vs Opto',
                 fontsize=12, fontweight='bold', y=1.01, color='#1a1a1a')

    plt.tight_layout()
    fig.savefig(join(SAVE_PATH, 'dim_summary.jpg'), dpi=180, bbox_inches='tight', facecolor=fig.get_facecolor())
    fig.savefig(join(SAVE_PATH, 'dim_summary.svg'), dpi=180, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close()


def main():
    """Estimate the dimension of every manifold and plot the summary."""
    results = estimate_all()
    plot_dimensions(results)


if __name__ == '__main__':
    main()
