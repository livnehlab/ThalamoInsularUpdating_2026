# change_in_satiation

How the responses of each group change from the start to the end of the
session. For every cell, the mean response over the first and the last trials
is taken, the cells of all mice are pooled, and each group's start-end
correlation and slope are plotted with their standard errors and compared
between groups.

## Structure

```
change_in_satiation/
├── cell_types_satiation_analyzer.py   shared: group comparisons (Holm corrected) and the summary figure
├── satiation_main_groups.py           rewarded trials; licks, consumption and prediction cells
└── satiation_prediction_errors.py     omission and then surprise trials; licks, the second main group
                                       and the prediction error cells
```

## Order

Both read `cell_types_classification.npy` and
`dict_mean_responses_per_trial.npy`, so they run after `classification/`, in
any order.
