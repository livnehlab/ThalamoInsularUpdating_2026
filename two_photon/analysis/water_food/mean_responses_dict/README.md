# Mean Responses Dictionaries

Builds the response dictionaries of the needs week, which the rest of
`water_food/` reads. Run these before the other scripts.

## Structure

```
mean_responses_dict/
    dict_mean_responses_needs_week.py           mean reward response of every
                                                cell, per day
    dict_mean_response_per_trial_needs_week.py  reward response of every cell,
                                                trial by trial
```

Both save into the week folder of each mouse.