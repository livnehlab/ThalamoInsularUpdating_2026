# Stability

Asks whether the reward response of a cell stays the same across the days of an
opto week, using only the trials before the first opto trigger.

## Structure

```
stability/
    stability_heatmaps.py       the responses of every cell on two days, in the
                                same cell order
    stability_correlations.py   correlation of the responses between days, per
                                mouse and over mice
```

`stability_correlations.py` needs the per-trial dictionary of the opto week,
built by `opto_thalamus/dict_responses_per_trial_opto_week`.
