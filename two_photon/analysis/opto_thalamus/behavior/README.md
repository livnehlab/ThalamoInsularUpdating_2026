# Opto Behaviour

Whether the light changed the behaviour, one measure per script, control days against the
opto day. Each script draws the measure over the day and a summary over the mice.

## Structure

```
behavior/
    behavior_analyzer.py        shared: the summary figures
    consumption.py              percentage of trials the reward was consumed in
    water_licks.py              licking through the trial, of the opto water week
    water_bouts.py              licking bouts, of the opto water week
    chewing.py                  chewing movements, of the opto food week
    pupil_delta_reward.py       pupil response to the reward
    pupil_delta_iti.py          pupil during the inter trial intervals
```

## Order

Independent of each other and of the rest of `opto_thalamus/`; they read the recordings
and the onset dictionaries directly.

`water_licks.py`, `water_bouts.py` and `chewing.py` read
`water_licks_onsets.npy` / `food_consumption_onsets.npy`. The two `pupil_delta_*` scripts
read `pupil_trials.npy` of each day, and run only on the mice whose videos are good
enough, listed at the top of each. `chewing.py` reads the orofacial movements from each
run's `_facemap_proc.npy` file, through `MainAnalyzer.find_movement_trials` in `core/`.
