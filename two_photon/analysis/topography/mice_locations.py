"""Overview figure of where every mouse was recorded.

Sits at the top of topography/. Draws the accepted cells of all mice of one
experiment into a single coordinate frame anchored on bregma, each mouse in its
own colour, so the fields of view can be compared against each other. EXPERIMENT
picks which one: the needs week of the water and food experiment, the REWARD week
of the optogenetic inhibition experiment, or the cell-type week of the response
types analysis.
"""
import numpy as np
from os.path import join

import matplotlib.pyplot as plt
from matplotlib.patches import Polygon

from core.config import *
from core.mouse import Mouse
from analysis.topography.topography_analyzer import TopographyAnalyzer, PIXEL_IN_UM

plt.rcParams['svg.fonttype'] = 'none'

REWARD = 'water'

# Per experiment: the mice, the week and days keys of config, and where the figure is saved
EXPERIMENTS = {
    'water_food': {'mice': ALL_MICE, 'week': 'needs_week', 'days': 'needs_days',
                   'path': join(RESULTS_PATH, 'water_food', 'topography', 'locations'), 'name': 'needs_cells_location'},
    'opto': {'mice': OPTO_MICE, 'week': f'opto_{REWARD}_week', 'days': f'opto_{REWARD}_days',
             'path': join(RESULTS_PATH, 'opto_thalamus', 'topography'), 'name': f'{REWARD}_cells_location'},
    'responses_types': {'mice': CELL_TYPES_MICE, 'week': 'cell_types_week', 'days': 'cell_types_days',
                        'path': join(RESULTS_PATH, 'responses_types', 'topography', 'locations'),
                        'name': 'cell_types_cells_location'}
}
EXPERIMENT = 'responses_types'

# Blank space kept around the outermost field of view, in pixels, so that no
# mouse is drawn against the edge of the figure.
AXIS_MARGIN_PX = 400

MOUSE_COLORS = [
    '#E6194B', '#3CB44B', '#4363D8', '#F58231', '#911EB4',
    '#42D4F4', '#F032E6', '#BFEF45', '#FABED4', '#469990'
]


def load_mouse_rois(mouse):
    """The ROI image of every accepted cell of a mouse, with its implant location."""
    cells_coord = mouse.week.main_analyzer.load_brain_rois(mouse.week)
    return cells_coord, mouse.location


def plot_mouse_rois(analyzer, ax, rois, angle, center_x, center_y, color):
    """Draw the cells of one mouse.

    The cells are rotated by the implant angle and placed so that the centre of
    the field of view falls on (center_x, center_y).
    """
    hulls = [analyzer.find_cell_new_location(roi, angle, center_x, center_y) for roi in rois]
    for hull in hulls:
        ax.add_patch(Polygon(hull, closed=True, facecolor=color, edgecolor='none', alpha=0.5))


def visualize_all_mice(all_mice, save_path, save_name):
    """Draw the fields of view of every mouse into one figure and save it.

    all_mice holds one (rois, location) pair per mouse, as returned by
    load_mouse_rois. The axes are drawn in pixels and relabelled in millimeters
    from bregma. The figure is saved as save_name in save_path.
    """
    analyzer = TopographyAnalyzer()
    centers_x, centers_y = [], []
    _, ax = plt.subplots()

    for i_mouse, (rois, location) in enumerate(all_mice):
        color = MOUSE_COLORS[i_mouse % len(MOUSE_COLORS)]
        center_x = location['bregma'] / PIXEL_IN_UM
        center_y = location['height'] / PIXEL_IN_UM
        plot_mouse_rois(analyzer, ax, rois, location['rotate'], center_x, center_y, color)
        centers_x.append(center_x)
        centers_y.append(center_y)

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

    plt.savefig(join(save_path, f'{save_name}.jpg'), transparent=True)
    plt.savefig(join(save_path, f'{save_name}.svg'), transparent=True)
    plt.close()


def main():
    """Load every mouse that took part in the chosen experiment and draw them together."""
    experiment = EXPERIMENTS[EXPERIMENT]
    mice_rois = []
    for mouse_dict in experiment['mice']:
        if experiment['week'] in mouse_dict:
            mouse = Mouse(mouse_dict, mouse_dict[experiment['days']], mouse_dict[experiment['week']],
                          mouse_dict['location'])
            mice_rois.append(load_mouse_rois(mouse))
            print(f'finished loading {mouse.name}')
    visualize_all_mice(mice_rois, experiment['path'], experiment['name'])


if __name__ == '__main__':
    main()
