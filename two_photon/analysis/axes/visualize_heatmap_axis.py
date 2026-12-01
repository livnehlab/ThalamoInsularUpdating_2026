"""Plot the ITI activity of day 2 as a heatmap, with its projection on the water axis.

For each mouse of the water consumption experiment with optogenetic inhibition,
takes the ITIs of day 2 up to the last trial used for the axis, sorts the cells
by how much their activity changes from the start to the end of that stretch,
and overlays the projection of the same ITIs on the day-2 (water) axis. Reads
the ITI dictionary and the projection dictionary from the 'axes' folder of the
week, and saves one figure per mouse under RESULTS_PATH/axes/ITIs_heatmap_axis.
"""
import numpy as np
import matplotlib.pyplot as plt
from os.path import join
from scipy.ndimage import uniform_filter1d

from core.config import *
from core.mouse import Mouse
from analysis.axes.axes_analyzer import AxesAnalyzer

MICE = OPTO_MICE
DAYS = 'opto_water_days'
WEEK = 'opto_water_week'

PATH = join(RESULTS_PATH, 'axes', 'ITIs_heatmap_axis')
SORT_ITIS = 10  # cells sorted by the change between the first and last 10 ITIs
SMOOTH_ITIS = 20  # smoothing window, in ITIs
TICK_SECONDS = 100

plt.rcParams['svg.fonttype'] = 'none'


def visualize(iti_df, dot_product, mouse_name, iti_size, sec_hz):
    """Plot the sorted, normalized ITI heatmap of one mouse with its projection on the water axis."""
    smooth_window = iti_size * SMOOTH_ITIS
    smoothed = uniform_filter1d(iti_df.values, size=smooth_window, axis=1)
    dot_product = uniform_filter1d(dot_product, size=smooth_window)

    sort_window = iti_size * SORT_ITIS
    n_frames = smoothed.shape[1]
    start_mean = smoothed[:, :sort_window].mean(axis=1)
    end_mean = smoothed[:, -sort_window:].mean(axis=1)
    sort_idx = np.argsort(end_mean - start_mean)
    sorted_heatmap = smoothed[sort_idx]

    row_min = sorted_heatmap.min(axis=1, keepdims=True)
    row_max = sorted_heatmap.max(axis=1, keepdims=True)
    normalized = (sorted_heatmap - row_min) / (row_max - row_min + 1e-8)
    clip_val = np.percentile(normalized, 80)
    normalized = np.clip(normalized, 0, clip_val)

    n_cells = normalized.shape[0]
    y_min = float(dot_product.min())
    y_max = float(dot_product.max())

    fig, ax = plt.subplots(figsize=(12, 8))
    fig.suptitle(f'{mouse_name} ITIs Heatmap', fontsize=14)

    # Heatmap, one row per cell.
    im = ax.imshow(
        normalized,
        aspect='auto',
        origin='lower',
        cmap='gray',
        extent=[0, n_frames, 0, n_cells],
        vmin=0,
        vmax=clip_val,
        zorder=0
    )
    ax.set_ylim(0, n_cells)

    # Left axis: cell numbers, every 50.
    cell_ticks = np.arange(0, n_cells + 1, 50)
    ax.set_yticks(cell_ticks)
    ax.set_yticklabels([str(c) for c in cell_ticks])
    ax.set_ylabel('Cell #', labelpad=8)
    ax.yaxis.set_label_position('left')
    ax.yaxis.tick_left()

    # Right axis: projection values.
    ax_val = ax.twinx()
    ax_val.set_ylim(y_min, y_max)
    ax_val.set_ylabel('Projection on water axis', labelpad=8)
    ax_val.yaxis.set_label_position('right')
    ax_val.yaxis.tick_right()

    # The projection is drawn on the heatmap axis, rescaled from its own range to the cell range.
    x = np.linspace(0, n_frames, len(dot_product))
    dp_normalized = (dot_product - y_min) / (y_max - y_min) * n_cells
    ax.plot(x, dp_normalized, color='red', linewidth=1.5, zorder=1)

    ax.set_xlabel('ITI time (s)')
    second_ticks = np.arange(0, n_frames + 1, TICK_SECONDS * sec_hz)
    ax.set_xticks(second_ticks)
    ax.set_xticklabels([f'{t / sec_hz:.0f}' for t in second_ticks])
    plt.colorbar(im, ax=ax_val, label='Normalized ITI')

    plt.tight_layout()
    plt.savefig(join(PATH, f'{mouse_name}_iti_heatmap.jpg'))
    plt.savefig(join(PATH, f'{mouse_name}_iti_heatmap.svg'))
    plt.close()


def main():
    """Plot the day-2 heatmap for every mouse that has the water optogenetic week."""
    for mouse_d in MICE:
        if WEEK not in mouse_d.keys():
            continue
        mouse = Mouse(mouse_d, mouse_d[DAYS], mouse_d[WEEK])
        day_name = mouse.days[1].name
        iti_dict_name = f'{mouse.name}_iti_dict.npy'
        day_iti = np.load(join(mouse.week.data_dir_path, 'axes', iti_dict_name), allow_pickle=True)[()][day_name]
        iti_size = day_iti['size_iti']

        products_dict = np.load(join(mouse.week.data_dir_path, 'axes', f'{mouse.name}_dot_products_dict.npy'),
                                allow_pickle=True)[()][day_name]
        length_day = AxesAnalyzer(mouse.sec_hz).day_length(products_dict)
        water_dp = np.array(products_dict['vector_2'][:length_day])
        cells_iti_df = day_iti['iti_df'].iloc[:, :length_day]
        visualize(cells_iti_df, water_dp, mouse.name, iti_size, mouse.sec_hz)
        print(f'finished {mouse.name}')


if __name__ == '__main__':
    main()
