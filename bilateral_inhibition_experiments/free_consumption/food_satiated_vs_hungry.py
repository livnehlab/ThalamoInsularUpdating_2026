import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import ttest_rel
plt.rcParams['svg.fonttype'] = 'none'

from configurations import *
FIG_PATH = os.path.join(MAIN_FIG_PATH, 'food_satiated_vs_hungry')


# ── Helpers ───────────────────────────────────────────────────────────────────

def change_in_consumption(values):
    """Cumulative food consumed = baseline minus each subsequent measurement."""
    baseline = values[0]
    return [baseline - v for v in values if v is not None]


def last_values(data_dict):
    """Return paired (control_last, opto_last) lists for all mice in a dict."""
    paired_c, paired_o = [], []
    for mouse_dict in data_dict.values():
        c = change_in_consumption(mouse_dict['control'])
        o = change_in_consumption(mouse_dict['opto'])
        if c and o:
            paired_c.append(c[-1])
            paired_o.append(o[-1])
    return paired_c, paired_o


def bar_stats(values):
    arr = np.array(values)
    return arr.mean(), arr.std() / np.sqrt(len(arr))


# ── Main plot ─────────────────────────────────────────────────────────────────

def make_combined_barplot():
    sat_c,  sat_o  = last_values(SATIATED_MICE)
    hung_c, hung_o = last_values(FOOD_MICE)

    p_sat  = round(ttest_rel(sat_c,  sat_o )[1] / 2, 3)  # one-tailed
    p_hung = round(ttest_rel(hung_c, hung_o)[1] / 2, 3)  # one-tailed

    fig, ax = plt.subplots(figsize=(7, 7))

    # x positions: satiated pair at 0,1 — hungry pair at 2.5,3.5
    positions = {
        'sat_c':  0,
        'sat_o':  1,
        'hung_c': 2.5,
        'hung_o': 3.5,
    }

    bar_width = 0.6
    colors = {'c': 'darkgray', 'o': 'darkred'}

    for key, vals, color in [
        ('sat_c',  sat_c,  colors['c']),
        ('sat_o',  sat_o,  colors['o']),
        ('hung_c', hung_c, colors['c']),
        ('hung_o', hung_o, colors['o']),
    ]:
        x   = positions[key]
        m, s = bar_stats(vals)
        ax.bar(x, m, width=bar_width, color=color, zorder=2)
        ax.errorbar(x, m, yerr=s, fmt='none', color='black',
                    capsize=5, linewidth=1.5, zorder=3)

    # Individual paired lines + dots
    for (xc, xo), vals_c, vals_o in [
        ((positions['sat_c'],  positions['sat_o']),  sat_c,  sat_o),
        ((positions['hung_c'], positions['hung_o']), hung_c, hung_o),
    ]:
        for c_val, o_val in zip(vals_c, vals_o):
            ax.plot([xc, xo], [c_val, o_val],
                    color='black', alpha=0.4, linewidth=0.8, zorder=4)
            ax.scatter([xc, xo], [c_val, o_val],
                       color='black', s=20, zorder=5)

    # x-axis labels
    ax.set_xticks([positions['sat_c'],  positions['sat_o'],
                   positions['hung_c'], positions['hung_o']])
    ax.set_xticklabels(['control', 'opto', 'control', 'opto'], fontsize=12)

    # Group labels below the tick labels
    ax.text(0.5,  -0.12, f'Satiated\np={p_sat}',
            ha='center', fontsize=12, transform=ax.get_xaxis_transform())
    ax.text(3.0,  -0.12, f'Hungry\np={p_hung}',
            ha='center', fontsize=12, transform=ax.get_xaxis_transform())

    ax.set_ylabel('Food consumed – change from baseline (g)', fontsize=12)
    ax.set_title('Food consumption: last measurement\ncontrol vs opto', fontsize=14)
    ax.spines[['top', 'right']].set_visible(False)

    plt.tight_layout()

    out_jpg = os.path.join(FIG_PATH, 'combined_satiated_hungry_barplot.jpg')
    out_svg = os.path.join(FIG_PATH, 'combined_satiated_hungry_barplot.svg')
    plt.savefig(out_jpg, dpi=150)
    plt.savefig(out_svg)
    plt.close()
    print(f'Saved:\n  {out_jpg}\n  {out_svg}')
    print(f'Satiated  p={p_sat}  (n={len(sat_c)} pairs)')
    print(f'Hungry    p={p_hung}  (n={len(hung_c)} pairs)')


if __name__ == '__main__':
    make_combined_barplot()
