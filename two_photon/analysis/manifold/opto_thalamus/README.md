# opto_thalamus

Manifolds of the mice of the water and food consumption experiments with
optogenetic inhibition. For every mouse, a manifold is built for the control day
and for the opto day. The analysis scripts compare, on both days, the trials
before the first light with the trials after it: the clusters shared, the time
spent in each cluster, the occupancy of the clusters along the trial, and the
position of each period on the manifold.

## Structure

```
opto_thalamus/
├── opto_days_processing.py        # control-day and opto-day manifolds of every mouse
│                                  # (Laplacian eigenmaps, or Isomap with ISOMAP set)
├── opto_trial_split.py            # called by it: clusters split into trials
├── opto_trial_types.py            # called by it: reward and neutral trials with and
│                                  # before the light, plotted as heatmaps; also a loader
├── shared_clusters.py             # clusters shared before and after the first light,
│                                  # control vs opto across mice
├── cluster_percentages.py         # time in each cluster before and after the first
│                                  # light, one figure per mouse
├── opto_clusters_distribution.py  # cluster occupancy similarity of reward trials with
│                                  # and before the light, control vs opto across mice
├── manifold_structure_by_time.py  # manifolds coloured by baseline vs light period
└── dimensions_estimation.py       # intrinsic dimension after the first reduction step
```

## Order

1. `opto_days_processing.py`. Saves
   `MANIFOLD_PATH/opto/<mouse>_{control,opto}_<reward>` and
   `<week>/manifold/binned_clusters_by_trials.npy`. With `ISOMAP = True`, it
   saves `MANIFOLD_PATH/opto_isomap/..._isomap` and
   `isomap_binned_clusters_by_trials.npy` instead.
2. Then any of the other scripts. `shared_clusters.py`,
   `opto_clusters_distribution.py` and `manifold_structure_by_time.py` have
   the same `ISOMAP` switch, which must match step 1.
   `cluster_percentages.py` and `dimensions_estimation.py` use the Laplacian
   eigenmaps manifolds only.

Figures go to `RESULTS_PATH/opto_thalamus/manifold/`, or `manifold_isomap/`.

## From outside this folder

- The mouse dictionaries of `core/config.py` with `opto_<reward>_days` and
  `opto_<reward>_week`, and `OPTO_MICE`. Days ending in `b` are skipped; of the
  others, the second is the control day and the third the opto day.
- The trial classification codes of `ExperimentConstants`, including the light
  trigger, and `MainAnalyzer.fix_opto_trials_classification`, which relabels
  the trials by the state of the light.
- The combined data dictionary of each day, and the shared modules of
  `manifold/` (see its README).

Light-trigger trials are left out of the manifolds, and only the first 450
trials are kept (`MAX_TRIALS`).
