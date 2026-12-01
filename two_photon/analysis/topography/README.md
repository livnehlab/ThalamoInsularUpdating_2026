# Topography (2-Photon) Analysis

Places the cells recorded in each mouse into one coordinate frame anchored on
bregma, so cells from different mice can be looked at together. Answers where a
given kind of cell sits inside the recorded area, and whether it is spread
evenly or concentrated at one end of it.

## Structure

```
topography/
    topography_analyzer.py        the shared coordinate transform, the pooling
                                  of several mice into one frame, the binning
                                  along an axis, and the plot of the result.
                                  No main()
    mice_locations.py             the fields of view themselves, one colour
                                  per mouse
    water_food_by_reward.py       cells shaded by the size of their water or
                                  food reward response

    cell_types/
        topography_cell_types_main.py   one map per cell type: licks,
                                  consumption, predictions, prediction errors
        topography_cell_types_pe.py     one map holding the five
                                  prediction-error subtypes together
        cell_types_density_plot.py      the same four types as a distribution
                                  along x and y, rather than as a map
        cell_types_density_plot_pe.py   the same, split into the five
                                  prediction-error subtypes
```

## The shared coordinate frame

`find_cell_new_location`, in `topography_analyzer.py`, rotates a cell's image by
the implant angle and shifts it so that the centre of the field of view falls on
the implant coordinates of that mouse. Every script uses that one transform, so
all six figures share a frame. `PIXEL_IN_UM` converts it to real distance, and
the axes are labelled in millimeters from bregma.

## Two kinds of output

- **Maps** (`mice_locations.py`, `water_food_by_reward.py`, both
  `topography_cell_types_*.py`) draw each cell as a polygon where it sits, the
  cells of interest over the remaining ones (in `topography_cell_types_pe.py`,
  cells classified as nothing are left out).
- **Density plots** (both `cell_types_density_plot*.py`) reduce each cell to a
  point, pool every mouse, and bin those points along x and along y. Each bin
  becomes the percentage of its cells belonging to a group, correlated against
  position: a gradient means the group is concentrated at one end.

The scripts are independent of each other and can be run in any order.

## Inputs

Coming from outside this folder, per week: the accepted cell ROIs (through
`load_brain_rois` in `core/`) for every script; `cell_types_classification.npy` from
`responses_types/` for the `cell_types/` scripts; and the needs-week
`dict_mean_responses.npy` from `water_food/mean_responses_dict/` for
`water_food_by_reward.py`.
