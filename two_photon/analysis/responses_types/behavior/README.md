# behavior

Licking behind the cell types experiment: lick rasters of the thirsty and the
hungry day, and one example cell's responses shown above the lick rate of the
same trials.

## Structure

```
behavior/
├── licks_raster.py                           lick raster of every mouse, one row per trial, grouped by trial type
└── single_cell_all_responses_with_licks.py   example cell with the lick rate of the same trials
```

## Order

`licks_raster.py` needs only `licks_onsets.npy` and `food_onsets.npy` from
`consumption_dicts/`. `single_cell_all_responses_with_licks.py` also needs
`pearson_classification_final.npy` from `classification/`.
