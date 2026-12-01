# Satiation (2-Photon) Analysis

Over a day the mouse becomes sated and its reward response changes. These scripts ask
whether that change follows the satiation itself, or only the change in how the mouse
licks, chews and looks while it consumes the reward. Each comparison is made within a day,
start against end, and across days, start against start.

## Structure

```
satiation/
    behavior_normalized/            the same comparisons, on trials matched for behaviour
    slope_corr_satiation.py         stability of the responses within a day and across days
    control_food_end_of_day_corr.py control, same food: end of day 3 against end of day 4 and
                                    against the start of day 4b
    example_scatter.py              example mouse for slope_corr_satiation.py
    example_trace_water.py          example cells, start of the day against its end
    example_trace_food.py           example cells, start of day 1a against day 1b
```

## Order

`slope_corr_satiation.py`, `example_scatter.py` and `control_food_end_of_day_corr.py` read
`dict_mean_responses_per_trial.npy` next to the week data, so it has to be built first.
For the opto weeks it is built by
`opto_thalamus/mean_responses_dict/dict_responses_per_trial_opto_week.py`, and for the
needs week (days 3, 4 and 4b in `control_food_end_of_day_corr.py`) by
`water_food/mean_responses_dict/dict_mean_response_per_trial_needs_week.py`.

The two example traces work off the recordings and need nothing built first.

`behavior_normalized/` has its own README.

Coming from outside this folder, per week: `water_licks_onsets.npy` and
`food_consumption_onsets.npy` from the behaviour pipeline, for the example traces.
