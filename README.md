# Thalamo-insular updating of physiological needs

Analysis code for the paper *Thalamo-insular updating of physiological needs*.

## Author

Yael Prilutski (https://github.com/yael-prilutski), Livneh lab, Weizmann Institute of Science.

## Structure

| folder | contents |
| --- | --- |
| `two_photon/` | two-photon imaging of insular cortex: water/food under thirst and hunger, optogenetic thalamus inhibition, response types, axes, manifolds, topography |
| `dopamine_experiment/` | dopamine fiber photometry combined with behavior |
| `bilateral_inhibition_experiments/` | bilateral inhibition of thalamus → InsCtx axons: task behavior, free consumption, insula fiber photometry |

Each folder has its own README with details, running instructions and running order.

## Requirements

Python 3 with `numpy`, `scipy`, `pandas`, `matplotlib`, `seaborn`, `scikit-learn`,
`statsmodels`, `matplotlib-venn`, `h5py` and `xmltodict`. Preprocessing also uses
`opencv-python` and `facemap`, and outputs of suite2p, CellReg and DeepLabCut.
One LFP script is in MATLAB.

## Usage

Set the data and results paths in each experiment's config file
(e.g. `two_photon/core/config.py`) before running. Scripts are run as modules
from inside their experiment folder, as described in that folder's README.

## Third-party code

`data_import.py` (in `dopamine_experiment/` and
`bilateral_inhibition_experiments/insula_fiber_photometry/`) is by Thomas Akam
(pyPhotometry), GPL v3.
