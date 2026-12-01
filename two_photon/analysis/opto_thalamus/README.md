# Optogenetic Thalamus (2-Photon) Analysis

Over a day the mouse becomes sated and its reward response changes. These scripts ask what
the light does to that change, comparing the two control days of each opto week to the
opto day.

## Structure

```
opto_thalamus/
    opto_analyzer.py                shared by the scripts: the traces and the population vector
    mean_responses_dict/            builds the response dictionaries the scripts read
    behavior/                       how the light affected the behaviour
    no_behavior/                    effect on ongoing activity, without trials
    cosine_similarity/              effect on the change of the population response over the day
    single_cells_groups/            effect on single neurons
    reward_omission_response_types/ optogenetic effect on different cell types
    correlation_matrix.py           effect on the correlation structure between the cells
    slope_stability.py              effect on the slope of the response over the trials
```

## Order

`mean_responses_dict/dict_responses_per_trial_opto_week.py` has to be built first. It
saves `dict_mean_responses_per_trial.npy` next to the week data, and every script in
`cosine_similarity/` and `single_cells_groups/`, as well as `slope_stability.py`, reads
it. `dict_mean_responses_opto_week.py` is built for `water_food/`, nothing here reads it.

`no_behavior/` and `correlation_matrix.py` work off the recordings and need nothing built
first. `behavior/` needs the onset dictionaries listed below.

`reward_omission_response_types/` is a chain of its own and has its own README.

Coming from outside this folder, per week: `water_licks_onsets.npy` and
`food_consumption_onsets.npy` from the behaviour pipeline, `opto_frames.npy` per day,
and the pupil and facemap outputs for the two `pupil_delta_*` scripts.
