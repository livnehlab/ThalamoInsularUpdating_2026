"""Shared helpers for the topography scripts.

Sits at the top of topography/, next to the scripts that import it. Holds the
transform placing a recorded cell into the common coordinate frame, the pooling
of several mice into that one frame, the binning used to ask whether a group of
cells is distributed unevenly along an axis, and the plot of the result.
No main().
"""
import numpy as np
from scipy.stats import pearsonr
from scipy.spatial import ConvexHull
from scipy.ndimage import rotate
import matplotlib.pyplot as plt

IMAGE_SIZE_PX = 512  # width and height of the field of view, in pixels
REAL_SIZE_UM = 906  # width and height of the same field of view, in micrometers
PIXEL_IN_UM = REAL_SIZE_UM / IMAGE_SIZE_PX

# Blank space left either side of the binned axis, in pixels, so the first
# and last bin are not drawn against the edge of the plot.
BIN_PADDING = 20


class TopographyAnalyzer:
    """Geometry and binning shared by every script in topography/."""

    def find_cell_new_location(self, roi, angle, x_offset, y_offset):
        """Place one cell of one mouse into the common coordinate frame.

        roi is the cell drawn on its own image of the field of view, holding 1 at
        the pixels of the cell and 0 everywhere else. The image is
        rotated by the implant angle and shifted so that the centre of the field
        of view falls on (x_offset, y_offset), the implant coordinates in pixels.
        Returns the convex hull of the cell, as the polygon the scripts draw.
        """
        rotated = rotate(roi, angle=angle, reshape=True, order=0)
        new_center = np.array(rotated.shape[::-1]) // 2

        ys, xs = np.where(rotated == 1)
        corrected_x = xs - new_center[0] + x_offset
        corrected_y = ys - new_center[1] + y_offset
        roi_coords = np.stack([corrected_x, corrected_y], axis=1)
        hull = ConvexHull(roi_coords)
        hull_coords = roi_coords[hull.vertices]
        return hull_coords

    def calculate_corr(self, locations, cell_types, n_groups):
        """Ask whether each group of cells is distributed unevenly along one axis.

        locations holds the position of every cell along the axis and cell_types
        its group. The axis is split into equal bins, each bin is reduced to the
        percentage of its cells belonging to each group, and that percentage is
        correlated against position.

        A first or last bin holding 0% of the group is dropped before correlating,
        whether the bin was empty or simply held none of this group. The same bin
        in the middle is kept as a real 0%.
        n_groups is passed in rather than counted off cell_types, so that a group
        holding no cells still gets an entry and the caller's group names stay
        lined up with the results.

        Returns the bin edges, the percentages per group, and the Pearson r and
        p of each group, rounded.
        """
        locations = np.asarray(locations)
        bins = np.linspace(min(locations), max(locations), 20)
        groups_by_bins = []
        for group in range(n_groups):
            group_values = []
            for i in range(len(bins) - 1):
                # Bins are half open, so the cell sitting exactly on the last edge
                # would fall outside all of them. The last bin takes it instead.
                if i == len(bins) - 2:
                    indices_in_bin = np.where((locations >= bins[i]) & (locations <= bins[i + 1]))[0]
                else:
                    indices_in_bin = np.where((locations >= bins[i]) & (locations < bins[i + 1]))[0]
                if len(indices_in_bin) == 0:
                    group_values.append(0)
                    continue
                group_values.append(len(
                    [cell_types[j] for j in indices_in_bin if cell_types[j] == group]) / len(indices_in_bin) * 100)
            groups_by_bins.append(group_values)

        corr_values = []
        for g in groups_by_bins:
            group_bins = bins.copy()[:-1]
            if g[0] == 0:
                g[0] = None
                group_bins = group_bins[1:]
            if g[-1] == 0:
                g[-1] = None
                group_bins = group_bins[:-1]
            pearsons = [round(v, 3) for v in pearsonr(group_bins, [i for i in g if i is not None])]
            corr_values.append(pearsons)
        return bins, groups_by_bins, corr_values

    def find_cells_locations(self, rois, angle, x_offset, y_offset):
        """The centre of every cell of one mouse, in the common coordinate frame.

        Reduces each cell to one point, the mean of its transformed hull, so that
        it can be binned along an axis.
        """
        cells_x = []
        cells_y = []
        for roi in rois:
            translated_coords = self.find_cell_new_location(roi, angle, x_offset, y_offset)
            cells_x.append(np.mean(translated_coords[:, 0]))
            cells_y.append(np.mean(translated_coords[:, 1]))
        return cells_x, cells_y

    def pool_cells_locations(self, all_mice):
        """Pool the cells of every mouse into one set of tags and locations.

        all_mice holds one (coordinates, tags, location) tuple per mouse. Every
        mouse is placed at its own implant coordinates first, so the pooled
        locations are comparable across mice.
        """
        all_tags = np.hstack([tags for _, tags, _ in all_mice])
        all_cells_x = []
        all_cells_y = []

        for coordinates, _, location in all_mice:
            x = location['bregma'] / PIXEL_IN_UM
            y = location['height'] / PIXEL_IN_UM
            locations_x, locations_y = self.find_cells_locations(coordinates, location['rotate'], x, y)
            all_cells_x.extend(locations_x)
            all_cells_y.extend(locations_y)

        return all_tags, all_cells_x, all_cells_y

    @staticmethod
    def scatter_plot_config(pair, axes_names, x_ticks, real_x_values):
        """Scatter one group's percentages against position, with a fitted line.

        pair holds the bin positions and the percentage in each bin. Bins dropped
        by calculate_corr come through as None and are left out of the fit.
        """
        if len(pair[0]) > 0 and len(pair[1]) > 0:
            plt.scatter(pair[0], pair[1])
            x_array = np.array([pair[0][i] for i in range(len(pair[0])) if pair[1][i] is not None])
            y_array = np.array([i for i in pair[1] if i is not None])
            slope, intercept = np.polyfit(x_array, y_array, 1)
            plt.plot(x_array, slope * x_array + intercept, '--', color='red')
            plt.xlabel(axes_names[0], size=20)
            plt.ylabel(axes_names[1], size=20)
            plt.xlim(pair[0][0] - BIN_PADDING, pair[0][-1] + BIN_PADDING)
            plt.xticks(x_ticks, real_x_values)
