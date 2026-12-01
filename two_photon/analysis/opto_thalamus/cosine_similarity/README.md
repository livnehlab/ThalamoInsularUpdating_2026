# Cosine Similarity

Whether the light blocks the change the population response goes through over a day.
Every trial is a population vector, compared to the mean of the first trials of that day,
so the similarity falls as the response drifts away from how the day started. The delta of
a day is that similarity before the light against after it, and the opto day is compared
to the two control days.

## Structure

```
cosine_similarity/
    cosine_similarity_plots.py                        the similarity of every trial, per mouse
    cosine_similarity_deltas.py                       the effect on the delta of each day
    cosine_similarity_deltas_immediate_effect.py      the same, measured as the light comes on
    cosine_similarity_delta_2_rewards_same_week.py    the delta without light, two rewards
    heatmap_rewards_over_time.py                      the responses the deltas are taken from
```

## Order

All of them read `dict_mean_responses_per_trial.npy`, so `mean_responses_dict/` has to be
built first. Beyond that they are independent of each other.

`cosine_similarity_plots.py`, `cosine_similarity_deltas.py` and
`..._immediate_effect.py` also read the onset dictionaries, to find the trials the light
was on. `cosine_similarity_delta_2_rewards_same_week.py` works on the needs week, where
there is no light: it measures the same delta from the start of a day to its end, which is
what the opto day is held against.

The population vector itself is built in `opto_analyzer.py`, so all of them measure it
the same way; a script only chooses which trials to average.
