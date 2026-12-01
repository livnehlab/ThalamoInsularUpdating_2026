# manifold

Manifolds of the population activity. For each recording, the activity of all
cells is binned and normalised, reduced to a few dimensions (two rounds of
Laplacian eigenmaps, or PCA followed by Isomap), and the time points are
clustered. The shared pipeline is in this folder; the scripts for the water and
food consumption experiment are in `water_food/`, and those for the experiments
with optogenetic inhibition in `opto_thalamus/`.

## Structure

```
manifold/
├── internal.py              # the pipeline: dataset folders, BIN / SCALE / REDUCE steps,
│                            # k-means clustering (elbow + consensus) -> cluster map
├── reduce_internal.py       # the REDUCE step: Laplacian eigenmaps, PCA, Isomap
├── manifold_analyzer.py     # shared constants (LEM parameters, MAX_CLUSTERS, MAX_TRIALS,
│                            # PROCESSING_PATH) and helpers: binning, normalisation,
│                            # split into trials, cluster occupancy similarity, paired stats
├── manifold_visualizer.py   # scatter plots of the manifold, cluster colours, loading labels
├── water_food/              # water vs food consumption, see its README
└── opto_thalamus/           # optogenetic inhibition, see its README
```

## Order

`internal.py`, `reduce_internal.py`, `manifold_analyzer.py` and
`manifold_visualizer.py` have no `main()`; they are used by the scripts of the
subfolders. In each subfolder the manifold creation script runs first, and the
analysis scripts read what it saves (see the subfolder READMEs).

## From outside this folder

- `core/`: `Mouse`, `Day`, `ExperimentConstants` and `config.py` (mouse
  dictionaries, `MANIFOLD_PATH`, `RESULTS_PATH`).
- The combined data dictionary of each recording day (`cells`, `water_licks`,
  `cues`, `trials_classification`).
- `PROCESSING_PATH` in `manifold_analyzer.py` is a placeholder: set it to a
  local folder. Manifolds are built there and then moved to `MANIFOLD_PATH`.
- Packages: numpy, scipy, pandas, matplotlib, statsmodels and scikit-learn 1.2
  or later.
- Imports are written as `from core...` and `from analysis.manifold...`, so
  every script is run as a module from `two_photon/`, e.g.
  `python -m analysis.manifold.water_food.single_day_manifold_creation`.

Clustering uses k-means without a fixed seed, so a rebuilt manifold gives
slightly different cluster maps from run to run. Cluster labels are -1 (time
points left out of the clustering) and 1 to 7; loading a label outside this
range raises an error.
