# Reward Omission Response Types

What the light does to cells grouped by how they respond when the reward is omitted. Every
cell is compared between its rewarded and omitted trials before the light, phase by phase
of the trial, and is grouped as similar (same response to both), not similar (a different
response to the omission), or no response. Cells that respond to the reward only are left
out everywhere, since with few omission trials their omission response cannot be told from
none. The groups are then followed before the first light and after the last one.

## Structure

```
reward_omission_response_types/
    calculate_similarity_reward_omission.py  per cell and phase: reward against omission, correlation and amplitude
    classify_cells.py                        picks each cell's best phase, groups the cells, heatmap per mouse
    percent_groups.py                        share of each group per day, across the mice
    dict_phases_over_time.py                 each cell's response on every trial, in its best phase
    corr_reward_omission_groups_pooled.py    before against after the light, per group, all mice pooled
```

## Order

```
calculate_similarity_reward_omission.py   -> <week>/cell_types/pearson_amp_classification_baseline.npy
classify_cells.py                         -> <week>/cell_types/cell_types_omission.npy
    percent_groups.py
    dict_phases_over_time.py              -> <week>/cell_types/dict_phase_responses_per_trial.npy
        corr_reward_omission_groups_pooled.py
```

Each script reads the output of the one above it. `percent_groups.py` and
`dict_phases_over_time.py` only need `classify_cells.py`, and can be run in either order.

Coming from outside this folder, per week: `water_licks_onsets.npy` and
`food_consumption_onsets.npy` from the behaviour pipeline, and
`significant_cells/smooth_significant_cells_responses.npy` and
`smooth_significant_omission_cells.npy`, the significant reward and omission cells of each
day, read by `classify_cells.py`.

## Notes

YP84 is skipped for water everywhere, as it has no omission trials in the water week.
`corr_reward_omission_groups_pooled.py` also skips YP83 for water, for a problem at the end
of its opto day.

On water days with fewer than 3 omissions with licks before the light,
`calculate_similarity_reward_omission.py` classifies the cells on the omissions of the
trial classification instead, aligned to the water delivery. This only concerns the
classification: `dict_phases_over_time.py` always takes the omissions with licks, at their
own onsets.
