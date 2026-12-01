# classification

Compares every cell's mean responses to rewarded, omission and surprise trials
in three phases of each day (first lick, last lick and reward onset on the
thirsty day; first lick, cue and reward onset on the hungry day), by shape
(Pearson correlation, the surprise response shifted by its lag) and by
amplitude, against thresholds from random groups of rewarded trials. Separately
finds which trial types each cell responds to at all. The two results are
combined to choose each cell's best phase and response type. The files saved
here in the week data folder are what the rest of `responses_types/` reads.

## Structure

```
classification/
├── cell_types_analyzer.py                         shared constants and steps: trial selection, windows,
│                                                  thresholds, lag, amplitude comparison, lick rate
├── calculate_similarity_by_shape_and_amplitude.py main script: shape and amplitude comparison per phase
│                                                  -> pearson_classification_final.npy
│                                                  -> cell_types_activity_2_sec_bl.npy (long responses for the heatmaps)
├── significant_cells.py                           which trial types each cell responds to
│                                                  -> significant_cells_responses.npy
├── classify_into_responses_types.py               best phase and response type of each cell
│                                                  -> cell_types_classification.npy
├── dict_mean_response_per_trial_by_phase.py       per trial mean response in the best phase
│                                                  -> dict_mean_responses_per_trial.npy
├── all_mice_classification_summary.py             bar plot of all group sizes across mice
├── scatter_perason_cell_types.py                  reward-omission against reward-surprise correlation per group
└── single_cell_surprise_licks_alignment.py        example cells: surprise response and licks shifted by the saved lag
```

## Order

1. `calculate_similarity_by_shape_and_amplitude.py` and `significant_cells.py`,
   in any order.
2. `classify_into_responses_types.py`.
3. `dict_mean_response_per_trial_by_phase.py`.
4. The three figure scripts, in any order.
