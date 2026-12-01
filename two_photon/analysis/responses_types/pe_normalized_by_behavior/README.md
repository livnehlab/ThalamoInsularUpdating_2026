# pe_normalized_by_behavior

For the enhanced, suppressed and specific prediction error cells, the
modulation index (MI) between the rewarded and the prediction error response
is computed twice: from all trials, and only from rewarded and prediction
error trials where the mouse behaved alike. Each script matches the trials on
one behaviour; everything else is shared in the analyzer. Each script saves one
figure per mouse and a summary across mice.

## Structure

```
pe_normalized_by_behavior/
├── analyzer_pe_behavior.py                 shared: trial matching, responses, MI, figures, the loop over mice
├── pe_normalized_anticipatory_licking.py   licks during the cue; omission, thirsty day
├── pe_normalized_to_licks_onset.py         time of the first lick; omission, thirsty day
├── pe_normalized_to_licks.py               number of licks; omission and surprise, thirsty day
├── pe_normalized_to_bouts.py               regularity of licking; omission and surprise, thirsty day
├── pe_normalized_pupil.py                  pupil size; omission and surprise, thirsty and then hungry day
└── pe_normalized_to_chewing.py             chewing; surprise, hungry day
```

A new behaviour is added by subclassing `PENormalizedByBehavior` and defining
`load_behaviour`, `trial_measures` and `is_match`.

## Order

All read `cell_types_classification.npy` and `pearson_classification_final.npy`,
so they run after `classification/`, in any order. They also read
`licks_onsets.npy` (thirsty day) or `food_onsets.npy` (hungry day), from
`consumption_dicts/`.
