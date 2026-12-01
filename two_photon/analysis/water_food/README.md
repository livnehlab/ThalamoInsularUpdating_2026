# Water / Food (2-Photon) Analysis

Compares how the cells respond to water and to food, and whether that response
holds across days and weeks.

## Structure

```
water_food/
    mean_responses_dict/        builds the response dictionaries the scripts read
    heatmaps_reward.py          the response of every cell per day, as heatmaps
    scatters_rewards.py         correlations of the responses between days
    food_corr_3_4.py            food response correlation, day 3 vs 4 and day 3 vs 1
    mi_between_weeks.py         modulation index between days, compared across weeks
    single_cells_response.py    the response of one cell, or of each cell
    stability/                  stability of the response across the opto days
```

## Order

The dictionaries have to be built first:

- `mean_responses_dict/`, for the needs week.
- For the opto weeks, `opto_thalamus/dict_mean_responses_opto_week` and
  `opto_thalamus/dict_responses_per_trial_opto_week`. `mi_between_weeks.py` and
  `stability/stability_correlations.py` read these.

After that the scripts are independent of each other and can be run in any order.
