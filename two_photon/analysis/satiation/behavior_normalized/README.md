# Satiation, Normalized for Behaviour

As the mouse becomes sated it also licks, chews and looks differently, and that alone could
change its reward response. Each script here keeps only the trials where one behaviour is
the same at the start and at the end of the day, or at the start of two days, and compares
the responses on those trials alone.

## Structure

```
behavior_normalized/
    satiation_analyzer.py   shared by the scripts: the matched responses, the correlations and the summary
    anticipatory_licks.py   matched on the licks between the cue and the water
    reward_licks.py         matched on the licks during water consumption
    licks_onset.py          matched on the latency of the first lick
    water_bouts.py          matched on the rhythm of the licking
    chewing.py              matched on chewing during food consumption
    pupil.py                matched on pupil size, water and food
    example_chew.py         example traces of licking and chewing on single food trials
```

Every script compares three pairs: start against end of day 1 on all trials, the same on the
matched trials, and the start of day 1 against the start of day 2 on the matched trials. In
`chewing.py` the end of day 1 is the start of day 1b; in `pupil.py` it is the end of day 1,
for food as well.

## Order

Every script except `example_chew.py` reads `dict_mean_responses_per_trial.npy` next to the
week data, so it has to be built first. For the opto weeks it is built by
`opto_thalamus/mean_responses_dict/dict_responses_per_trial_opto_week.py`.

`example_chew.py` works off the recordings and needs nothing built first.

Coming from outside this folder, per week: `water_licks_onsets.npy` and
`food_consumption_onsets.npy` from the behaviour pipeline, `pupil_trials.npy` per day for
`pupil.py`, and the orofacial movements from `MainAnalyzer.find_movement_trials` in
`core/` for `chewing.py` and `example_chew.py`.
