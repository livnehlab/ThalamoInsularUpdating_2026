# Response Dictionaries

Builds the response dictionaries of the opto weeks. Both save next to the week data, and
both read `water_licks_onsets.npy` / `food_consumption_onsets.npy` for the trials the
mouse consumed the reward in and the frame it consumed it at.

## Structure

```
mean_responses_dict/
    dict_mean_responses_opto_week.py       mean reward response of every cell
    dict_responses_per_trial_opto_week.py  the same, trial by trial, with the omissions
```

## Order

Both are independent of each other.

- `dict_mean_responses_opto_week.py` saves `dict_mean_responses.npy`, one entry per day,
  averaged over the first trials. It is read by `water_food/`, not from here.
- `dict_responses_per_trial_opto_week.py` saves `dict_mean_responses_per_trial.npy`, one
  value per cell per trial. `cosine_similarity/`, `single_cells_groups/` and
  `slope_stability.py` all read it.
