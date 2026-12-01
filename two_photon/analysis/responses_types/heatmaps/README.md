# heatmaps

Heatmaps of the response type groups, one row per cell, with each cell's
responses in its best phase. The surprise responses are shifted by the lag
found in the classification.

## Structure

```
heatmaps/
├── response_types_heatmap.py   rewarded, omission and surprise responses side by side;
│                               one figure for the main groups, one for the prediction error groups
└── PE_heatmap_2_columns.py     prediction error cells: rewarded response and the response of the trial type
                                that carries the prediction error
```

## Order

Both read `cell_types_classification.npy` and `cell_types_activity_2_sec_bl.npy`,
so they run after `classification/`.
