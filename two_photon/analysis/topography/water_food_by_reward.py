"""Cells drawn by how strongly they responded to water or to food.

Sits at the top of topography/. Places every cell of every mouse in the common
coordinate frame and shades it by the size of its response to one of the two
rewards. Cells responding in opposite directions to the two rewards are drawn in
their own colour instead. One figure per mouse, and one holding all of them.
"""
import numpy as np
from os.path import join

import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
import matplotlib.colors as mcolors

from core.config import *
from core.mouse import Mouse
from analysis.topography.topography_analyzer import TopographyAnalyzer, PIXEL_IN_UM

plt.rcParams['svg.fonttype'] = 'none'

MICE = ALL_MICE
WEEK_TYPE = 'needs_week'
DAYS = 'needs_days'

DAY_WATER = 2
DAY_FOOD = 4

FOOD_COLOR = '#960000'
WATER_COLOR = '#093591'
MIDDLE_COLOR = '#cccaca'
OPPOSITE_COLOR = 'forestgreen'

# Blank space kept around the outermost field of view, in pixels, so that no
# mouse is drawn against the edge of the figure.
AXIS_MARGIN_PX = 400

OUTPUT_PATH = join(RESULTS_PATH, 'water_food', 'topography')


class CellsByRewardResponse:
    """The cells of one mouse, ordered and shaded by their response to one reward."""

    def __init__(self, mouse, reward):
        self.mouse = mouse
        self.reward = reward
        self.responses_dict_path = join(self.mouse.week.data_dir_path, 'dict_mean_responses.npy')

    def find_opposite_cells(self, responses):
        """The cells responding in opposite directions to water and to food.

        A cell counts as opposite only if both responses stand: when one is at
        least 1.5 times smaller than the other it is treated as no response.
        """
        day_water = responses[f'day_{DAY_WATER}']['water_reward']
        day_food = responses[f'day_{DAY_FOOD}']['food_reward']

        opposite_cells = []
        for cell in range(len(day_water)):
            v1 = day_water[cell]
            v2 = day_food[cell]
            if v1 * v2 < 0:
                if abs(v1 / v2) >= 1.5:
                    v2 = 0
                elif abs(v2 / v1) >= 1.5:
                    v1 = 0
                if v1 != 0 and v2 != 0:
                    opposite_cells.append(cell)
        return opposite_cells

    def run(self):
        """The cells of this mouse, split into opposite cells and the rest.

        The rest are ordered from the weakest response to the strongest, so the
        strongest are drawn last and stay visible where cells overlap, and each
        carries a 0 to 1 shade taken against the 95th percentile of the responses.
        """
        cells_coord = self.mouse.week.main_analyzer.load_brain_rois(self.mouse.week)
        responses = np.load(self.responses_dict_path, allow_pickle=True)[()]
        opposite = self.find_opposite_cells(responses)
        if self.reward == 'water':
            cells_responses = np.abs(responses[f'day_{DAY_WATER}']['water_reward'])
        else:
            cells_responses = np.abs(responses[f'day_{DAY_FOOD}']['food_reward'])
        sorted_indices = [i for i in np.argsort(cells_responses) if i not in opposite]
        sorted_coordinates = [cells_coord[i] for i in sorted_indices]
        opposite_coordinates = [cells_coord[i] for i in opposite]
        max_response = np.percentile(cells_responses, 95)
        color_scale_per_cell = [round(min(cells_responses[i] / max_response, 1), 1) for i in sorted_indices]
        return sorted_coordinates, opposite_coordinates, self.mouse.location, color_scale_per_cell


def plot_rois(analyzer, ax, rois, angle, center_x, center_y, color, color_scale, gradual_color=True):
    """Draw a set of cells, either in one flat colour or shaded by color_scale.

    The gradient runs from MIDDLE_COLOR at no response to color at the strongest,
    so that a weakly responding cell stays visible without dominating the figure.
    """
    if gradual_color:
        cmap = mcolors.LinearSegmentedColormap.from_list('custom_colormap', [MIDDLE_COLOR, color], N=len(rois))
    for i, roi in enumerate(rois):
        selected_color = cmap(color_scale[i]) if gradual_color else color
        translated_coords = analyzer.find_cell_new_location(roi, angle, center_x, center_y)
        polygon = Polygon(translated_coords, closed=True, facecolor=selected_color, edgecolor='none', alpha=0.8)
        ax.add_patch(polygon)


def visualize_all_mice(all_mice, name, reward, svg=False):
    """Draw the cells of every mouse in all_mice into one figure and save it.

    all_mice holds one tuple per mouse, as returned by CellsByRewardResponse.run.
    The axes are drawn in pixels and relabelled in millimeters from bregma.
    """
    analyzer = TopographyAnalyzer()
    figures_path = join(OUTPUT_PATH, f'by_{reward}')
    _, ax = plt.subplots()

    centers_x = [location['bregma'] / PIXEL_IN_UM for _, _, location, _ in all_mice]
    centers_y = [location['height'] / PIXEL_IN_UM for _, _, location, _ in all_mice]
    reward_color = WATER_COLOR if reward == 'water' else FOOD_COLOR

    for cells, opposite_cells, location, color_scale in all_mice:
        center_x = location['bregma'] / PIXEL_IN_UM
        center_y = location['height'] / PIXEL_IN_UM
        angle = location['rotate']
        plot_rois(analyzer, ax, opposite_cells, angle, center_x, center_y, OPPOSITE_COLOR,
                  color_scale=[], gradual_color=False)
        plot_rois(analyzer, ax, cells, angle, center_x, center_y, reward_color, color_scale, True)

    ax.set_aspect('equal')
    ax.set_xlim(np.min(centers_x) - AXIS_MARGIN_PX, np.max(centers_x) + AXIS_MARGIN_PX)
    ax.set_ylim(np.min(centers_y) - AXIS_MARGIN_PX, np.max(centers_y) + AXIS_MARGIN_PX)

    pixel_in_mm = PIXEL_IN_UM / 1000
    xticks_mm = [-1, 0, 1]
    ax.set_xticks([tick / pixel_in_mm for tick in xticks_mm])
    ax.set_xticklabels([str(tick) for tick in xticks_mm])
    yticks_mm = [-4, -3]
    ax.set_yticks([tick / pixel_in_mm for tick in yticks_mm])
    ax.set_yticklabels([str(tick) for tick in yticks_mm])
    ax.set_xlabel('mm')
    ax.set_ylabel('mm')

    ext = 'svg' if svg else 'jpg'
    plt.savefig(join(figures_path, f'{name}_{reward}_cells_location.{ext}'), transparent=True)
    plt.close()


def main():
    """Draw one figure per mouse and one holding all of them, for each reward."""
    for reward in ['water', 'food']:
        mice_rois = []
        for mouse_dict in MICE:
            if WEEK_TYPE in mouse_dict:
                mouse = Mouse(mouse_dict, mouse_dict[DAYS], mouse_dict[WEEK_TYPE], mouse_dict['location'])
                mice_coord = CellsByRewardResponse(mouse, reward).run()
                visualize_all_mice([mice_coord], mouse.name, reward)
                print(f'finished figures creation for {mouse.name}')
                mice_rois.append(mice_coord)
        visualize_all_mice(mice_rois, 'all_mice', reward, svg=True)


if __name__ == '__main__':
    main()