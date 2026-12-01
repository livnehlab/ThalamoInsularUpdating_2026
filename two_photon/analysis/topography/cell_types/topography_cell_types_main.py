"""Where the cells of one type sit inside the recorded area.

Sits in topography/cell_types/. One figure per cell type and per reward: the
cells of that type in the type's colour, over every other cell of the mouse in
grey.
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

PREDICTION_ERROR_TYPES = ['general', 'enhanced', 'suppressed', 'specific', 'signed']

# Blank space kept around the outermost field of view, in pixels, so that no
# mouse is drawn against the edge of the figure.
AXIS_MARGIN_PX = 400

OTHER_COLOR = 'gray'
COLORS_DICT = {
    'licks': 'green',
    'consumption': 'red',
    'predictions': 'blue',
    'prediction_error': 'yellow'
}

OUTPUT_PATH = join(RESULTS_PATH, 'responses_types', 'topography', 'main')


class TopographyCellTypes:
    """The cells of one mouse, split into one cell type and everything else."""

    def __init__(self, mouse, group):
        self.mouse = mouse
        self.group = group
        self.classification_dict = join(self.mouse.week.data_dir_path, 'cell_types_classification.npy')

    def coordinates_by_cell_types(self, cells_coord, reward):
        """The cells carrying this type, and all the other cells of the mouse.

        The prediction-error type is the union of its five subtypes, counted once
        each; the other types are read straight out of the classification.
        """
        dict_types = np.load(self.classification_dict, allow_pickle=True)[()]
        if self.group == 'prediction_error':
            cells_group = list(set(np.hstack([
                dict_types[f'{reward}_{cell_type}_prediction_errors']
                for cell_type in PREDICTION_ERROR_TYPES]).astype(int)))
        else:
            cells_group = dict_types[f'{reward}_{self.group}']

        coordinates_other_cells = [cells_coord[i] for i in range(len(cells_coord)) if i not in cells_group]
        coordinates_group = [cells_coord[i] for i in cells_group]
        return coordinates_group, coordinates_other_cells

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


def visualize_group(all_mice, ax, color):
    """Draw every mouse, the other cells first so the type stays on top of them.

    Returns the centre of each mouse, which the caller uses to set the limits.
    """
    analyzer = TopographyAnalyzer()
    centers_x = []
    centers_y = []

    for (group, other_cells), location in all_mice:
        center_x = location['bregma'] / PIXEL_IN_UM
        center_y = location['height'] / PIXEL_IN_UM
        angle = location['rotate']
        plot_rois(analyzer, ax, other_cells, angle, center_x, center_y, OTHER_COLOR)
        plot_rois(analyzer, ax, group, angle, center_x, center_y, color)
        centers_x.append(center_x)
        centers_y.append(center_y)
    return centers_x, centers_y


def visualize_all_mice(all_mice, name, reward_type, color):
    """Draw the mice of all_mice into one figure and save it.

    The axes are drawn in pixels and relabelled in millimeters from bregma.
    """
    _, ax = plt.subplots()
    centers_x, centers_y = visualize_group(all_mice, ax, color)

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

    plt.savefig(join(OUTPUT_PATH, f'{name}_{reward_type}.jpg'), transparent=True)
    plt.savefig(join(OUTPUT_PATH, f'{name}_{reward_type}.svg'), transparent=True)
    plt.close()


def main():
    """Draw every cell type, once per mouse and once over all mice."""
    for group_type, color in COLORS_DICT.items():
        mice_rois = []
        for mouse_dict in MICE:
            if WEEK_TYPE in mouse_dict:
                mouse = Mouse(mouse_dict, mouse_dict[DAYS], mouse_dict[WEEK_TYPE], mouse_dict['location'])
                mice_coord = TopographyCellTypes(mouse, group_type).run()
                visualize_all_mice([[mice_coord[0], mice_coord[2]]], f'{mouse.name}_{group_type}', 'water', color)
                visualize_all_mice([[mice_coord[1], mice_coord[2]]], f'{mouse.name}_{group_type}', 'food', color)
                mice_rois.append(mice_coord)
        visualize_all_mice([[m[0], m[2]] for m in mice_rois], f'all_mice_{group_type}', 'water', color)
        visualize_all_mice([[m[1], m[2]] for m in mice_rois], f'all_mice_{group_type}', 'food', color)


if __name__ == '__main__':
    main()
