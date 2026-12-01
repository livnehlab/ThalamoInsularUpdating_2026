# water_food

Manifolds of the mice of the water and food consumption experiment. For every
mouse, a manifold is built from day 1, where water and food trials are mixed,
and from three pairs of days: two days with the same reward (water-water,
food-food), and a water day with a food day (water-food). The analysis scripts
compare, between the trials of each pair, the occupancy of the clusters along
the trial and the transitions between clusters.

## Structure

```
water_food/
├── single_day_manifold_creation.py      # day-1 manifold of every mouse (0.5 s bins)
├── single_day_trial_split.py            # called by it: day-1 clusters split into trials,
│                                        # saved, and plotted as heatmaps
├── two_days_manifold_creation.py        # the water-water, food-food and water-food
│                                        # manifolds of every mouse (1 s bins)
├── two_days_trial_split.py              # called by it: two-day clusters split into trials
├── two_days_trial_types.py              # called by it: drank and ate trials of each
│                                        # manifold, plotted as heatmaps; also a loader
├── two_days_structure_visualization.py  # one plane of the water-food manifold, by day
├── clusters_distribution.py             # cluster occupancy similarity of each pair,
│                                        # compared across mice
└── transition_similarity.py             # cluster transition similarity of each pair,
                                         # compared across mice
```

## Order

1. `single_day_manifold_creation.py`. Saves `MANIFOLD_PATH/day1/<mouse>_day1`
   and `<week>/manifold/clusters_by_trials_day1.npy`.
2. `two_days_manifold_creation.py`. Saves
   `MANIFOLD_PATH/water_food/<mouse>_{water_water,food_food,water_food}` and
   `<week>/manifold/binned_clusters_by_trials.npy`.
3. Then, in any order:
   - `clusters_distribution.py` and `transition_similarity.py`, which need 1
     and 2.
   - `two_days_structure_visualization.py`, which needs 2.

Figures go to `RESULTS_PATH/water_food/manifold/`.

## From outside this folder

- The mouse dictionaries of `core/config.py` with `needs_days` and
  `needs_week`. The days are taken in order: day 1, the water day, day 3, the
  food day.
- `<week>/rewards_indexes_onsets.npy`: the indexes of the drank and ate trials
  of each day (`day_1` to `day_4`).
- The combined data dictionary of each day, and the shared modules of
  `manifold/` (see its README).

Day 1 is binned at 0.5 s and the two-day manifolds at 1 s.
