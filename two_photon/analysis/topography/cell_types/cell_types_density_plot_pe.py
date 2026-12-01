"""How the five prediction-error types are distributed across the recorded area.

Sits in topography/cell_types/. The same density analysis as
cell_types_density_plot.py, but splitting the prediction-error cells into their
five subtypes instead of treating them as one group.
"""
import numpy as np
from os.path import join

import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, FormatStrFormatter

from core.config import *
from core.mouse import Mouse
from analysis.topography.topography_analyzer import TopographyAnalyzer, PIXEL_IN_UM

plt.rcParams['svg.fonttype'] = 'none'

MICE = CELL_TYPES_MICE
WEEK_TYPE = 'cell_types_week'
DAYS = 'cell_types_days'

GROUPS = ['general', 'enhanced', 'suppressed', 'specific', 'signed']

OUTPUT_PATH = join(RESULTS_PATH, 'responses_types', 'topography', 'density_plots_pe')


class DensityByPredictionError:
    """The prediction-error cells of one mouse, tagged with their subtype."""

    def __init__(self, mouse, reward):
        self.mouse = mouse
        self.reward = reward
        self.classification_dict = join(self.mouse.week.data_dir_path, 'cell_types_classification.npy')

    def coordinates_by_cell_types(self, cells_coord):
        """The prediction-error cells, with a tag saying which subtype each holds.

        A cell belonging to more than one subtype is kept once per subtype, so it
        counts towards each of them.
        """
        dict_types = np.load(self.classification_dict, allow_pickle=True)[()]

        coordinates = []
        cells_tags = []
        for i_group, name in enumerate(GROUPS):
            group_cells = dict_types[f'{self.reward}_{name}_prediction_errors']
            for cell in np.array(group_cells).astype(int):
                coordinates.append(cells_coord[cell])
                cells_tags.append(i_group)

        if len(coordinates) != len(cells_tags):
            raise ValueError(f'{self.mouse.name}: {len(coordinates)} cells but {len(cells_tags)} tags')
        return coordinates, cells_tags

    def run(self):
        """The coordinates and tags of this mouse, with its implant location."""
        cells_coord = self.mouse.week.main_analyzer.load_brain_rois(self.mouse.week)
        coordinates, cells_tags = self.coordinates_by_cell_types(cells_coord)
        return coordinates, cells_tags, self.mouse.location


def visualize_plot_by_groups(x_bins, groups_by_x_bins, y_bins, groups_by_y_bins, reward, corr_x, corr_y):
    """One subplot per subtype and axis, each with its correlation in the title."""
    pixel_in_mm = PIXEL_IN_UM / 1000
    real_x_values = [-1, 1]
    xticks = [tick / pixel_in_mm for tick in real_x_values]
    real_y_values = [-4, -2.5]
    y_ticks = [tick / pixel_in_mm for tick in real_y_values]

    analyzer = TopographyAnalyzer()
    plt.figure(figsize=(34, 24))
    plt.suptitle(f'Density plots PE cell types - {reward}', fontsize=30)

    for i in range(len(GROUPS)):
        plt.subplot(2, 5, i + 1)
        plt.title(f'X axis- {GROUPS[i]}: \ncorr {corr_x[i][0]}, p {corr_x[i][1]}', fontsize=25)
        analyzer.scatter_plot_config([x_bins[:-1], groups_by_x_bins[i]], ['x axis', 'percentage cells'],
                                     xticks, real_x_values)
        plt.ylim(bottom=0)
        plt.gca().yaxis.set_major_locator(MultipleLocator(5))
        plt.gca().yaxis.set_major_formatter(FormatStrFormatter('%d'))

        plt.subplot(2, 5, 6 + i)
        plt.title(f'Y axis- {GROUPS[i]}: \ncorr {corr_y[i][0]}, p {corr_y[i][1]}', fontsize=25)
        analyzer.scatter_plot_config([y_bins[:-1], groups_by_y_bins[i]], ['y axis', 'percentage cells'],
                                     y_ticks, real_y_values)
        plt.ylim(bottom=0)
        plt.gca().yaxis.set_major_locator(MultipleLocator(5))
        plt.gca().yaxis.set_major_formatter(FormatStrFormatter('%d'))

    plt.savefig(join(OUTPUT_PATH, f'{reward}_groups_correlation_PE.jpg'))
    plt.savefig(join(OUTPUT_PATH, f'{reward}_groups_correlation_PE.svg'))
    plt.close()


def process_all_mice(all_mice, reward):
    """Pool every mouse, bin the cells along both axes, and draw the figure."""
    analyzer = TopographyAnalyzer()
    mice_tags, all_cells_x, all_cells_y = analyzer.pool_cells_locations(all_mice)
    x_bins, groups_by_x_bins, pearsons_x = analyzer.calculate_corr(all_cells_x, mice_tags, len(GROUPS))
    y_bins, groups_by_y_bins, pearsons_y = analyzer.calculate_corr(all_cells_y, mice_tags, len(GROUPS))
    visualize_plot_by_groups(x_bins, groups_by_x_bins, y_bins, groups_by_y_bins, reward, pearsons_x, pearsons_y)


def main():
    """Draw the prediction-error density figure of both rewards, over all mice."""
    mice_water = []
    mice_food = []
    for mouse_dict in MICE:
        if WEEK_TYPE in mouse_dict:
            mouse = Mouse(mouse_dict, mouse_dict[DAYS], mouse_dict[WEEK_TYPE], mouse_dict['location'])
            mice_water.append(DensityByPredictionError(mouse, 'water').run())
            mice_food.append(DensityByPredictionError(mouse, 'food').run())
            print(f'finished {mouse.name}')
    for reward, all_mice in [('water', mice_water), ('food', mice_food)]:
        process_all_mice(all_mice, reward)


if __name__ == '__main__':
    main()
