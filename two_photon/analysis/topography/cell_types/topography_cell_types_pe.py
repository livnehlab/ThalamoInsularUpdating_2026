"""Where the five prediction-error subtypes sit inside the recorded area.

Sits in topography/cell_types/. One figure per reward, holding all five subtypes
in their own colours over the mouse's other classified cells in grey (cells
classified as nothing are not drawn).
"""
import numpy as np
from os.path import join

import matplotlib.pyplot as plt
from matplotlib.patches import Polygon

from core.config import *
from core.mouse import Mouse
from analysis.topography.topography_analyzer import TopographyAnalyzer, PIXEL_IN_UM

plt.rcParams['svg.fonttype'] = 'none'

MICE = CELL_TYPES_MICE
WEEK_TYPE = 'cell_types_week'
DAYS = 'cell_types_days'

# Blank space kept around the outermost field of view, in pixels, so that no
# mouse is drawn against the edge of the figure.
AXIS_MARGIN_PX = 400

OTHER_COLOR = 'gray'
COLORS_DICT = {
    'general': 'green',
    'enhanced': 'red',
    'suppressed': 'blue',
    'specific': 'yellow',
    'signed': 'purple'
}

OUTPUT_PATH = join(RESULTS_PATH, 'responses_types', 'topography', 'prediction_error')


class TopographyPE:
    """The prediction-error cells of one mouse, split by subtype."""

    def __init__(self, mouse):
        self.mouse = mouse
        self.classification_dict = join(self.mouse.week.data_dir_path, 'cell_types_classification.npy')

    def coordinates_by_cell_types(self, cells_coord, reward):
        """One list of coordinates per subtype, in the order of COLORS_DICT.

        A last list is appended holding the cells that carry no subtype and were
        not classified as nothing, which are drawn behind the subtypes.
        """
        dict_types = np.load(self.classification_dict, allow_pickle=True)[()]
        cells_groups = [dict_types[f'{reward}_{response_type}_prediction_errors']
                        for response_type in COLORS_DICT]
        other_cells = [
            i for i in range(dict_types['n_cells'])
            if i not in np.concatenate(cells_groups).astype(int) and i not in dict_types[f'{reward}_nothing']]
        cells_groups.append(other_cells)
        coordinates = [[cells_coord[i] for i in group] for group in cells_groups]
        return coordinates

    def run(self):
        """The coordinates of both rewards, with the implant location of the mouse."""
        cells_coord = self.mouse.week.main_analyzer.load_brain_rois(self.mouse.week)
        coordinates_water = self.coordinates_by_cell_types(cells_coord, 'water')
        coordinates_food = self.coordinates_by_cell_types(cells_coord, 'food')
        print(f'finished {self.mouse.name}')
        return coordinates_water, coordinates_food, self.mouse.location


def plot_rois(analyzer, ax, rois, angle, center_x, center_y, color):
    """Draw a set of cells in one flat colour."""
    for roi in rois:
        translated_coords = analyzer.find_cell_new_location(roi, angle, center_x, center_y)
        polygon = Polygon(translated_coords, closed=True, facecolor=color, edgecolor='none', alpha=0.8)
        ax.add_patch(polygon)


def visualize_group(all_mice, ax):
    """Draw every mouse, the remaining cells first so the subtypes stay on top.

    Returns the centre of each mouse, which the caller uses to set the limits.
    """
    analyzer = TopographyAnalyzer()
    centers_x = []
    centers_y = []

    for coordinates, location in all_mice:
        center_x = location['bregma'] / PIXEL_IN_UM
        center_y = location['height'] / PIXEL_IN_UM
        angle = location['rotate']
        plot_rois(analyzer, ax, coordinates[-1], angle, center_x, center_y, OTHER_COLOR)
        for group_n, group_name in enumerate(COLORS_DICT):
            plot_rois(analyzer, ax, coordinates[group_n], angle, center_x, center_y, COLORS_DICT[group_name])
        centers_x.append(center_x)
        centers_y.append(center_y)
    return centers_x, centers_y


def visualize_all_mice(all_mice, name, reward_type):
    """Draw the mice of all_mice into one figure and save it.

    The axes are drawn in pixels and relabelled in millimeters from bregma.
    """
    _, ax = plt.subplots()
    centers_x, centers_y = visualize_group(all_mice, ax)

    ax.set_aspect('equal')
    ax.set_xlim(np.min(centers_x) - AXIS_MARGIN_PX, np.max(centers_x) + AXIS_MARGIN_PX)
    ax.set_ylim(np.min(centers_y) - AXIS_MARGIN_PX, np.max(centers_y) + AXIS_MARGIN_PX)

    pixel_in_mm = PIXEL_IN_UM / 1000
    xticks = ax.get_xticks()
    ax.set_xticks(xticks)
    ax.set_xticklabels([f'{tick * pixel_in_mm:.2f}' for tick in xticks])
    yticks = ax.get_yticks()
    ax.set_yticks(yticks)
    ax.set_yticklabels([f'{tick * pixel_in_mm:.2f}' for tick in yticks])
    ax.set_xlabel('mm')
    ax.set_ylabel('mm')

    plt.savefig(join(OUTPUT_PATH, f'{name}_{reward_type}.svg'), transparent=True)
    plt.close()


def main():
    """Draw the prediction-error subtypes, once per mouse and once over all mice."""
    mice_rois = []
    for mouse_dict in MICE:
        if WEEK_TYPE in mouse_dict:
            mouse = Mouse(mouse_dict, mouse_dict[DAYS], mouse_dict[WEEK_TYPE], mouse_dict['location'])
            mice_coord = TopographyPE(mouse).run()
            visualize_all_mice([[mice_coord[0], mice_coord[2]]], mouse.name, 'water')
            visualize_all_mice([[mice_coord[1], mice_coord[2]]], mouse.name, 'food')
            mice_rois.append(mice_coord)
    visualize_all_mice([[m[0], m[2]] for m in mice_rois], 'all_mice', 'water')
    visualize_all_mice([[m[1], m[2]] for m in mice_rois], 'all_mice', 'food')


if __name__ == '__main__':
    main()
