# Bilateral Inhibition Behavior Analysis

Behavioral analysis code for the bilateral inhibition (Thalamus -> InsCtx axons) experiments: comparing
control vs. opto days on water/food consumption and licking behavior.

## Structure

```
core/
    configurations.py   mouse metadata, raw signal codes, trial classification
                        codes, frame rate, base path
    mouse.py             Mouse class - loads a mouse's Day objects
    day.py                Day class - loads a single day's processed data (day_data.json)

analysis/
    preprocessing/
        analyzing_video.py    preprocessing: DLC-based pellet position tracking
                              and grab-frame ("increase") detection
        create_day_data.py    preprocessing: raw MonkeyLogic .mat + rig signals
                              (exp_data.npy) -> per-day trial-aligned JSON
        classify_trials.py    preprocessing: classifies each trial (drank/ate/
                              not_drank/not_ate/neutral/problem/dropped_pellet)
    bw_comparison.py             analysis: body weight, control vs. opto
    compare_water_consumption.py analysis: water consumption, control vs. opto
    compare_food_consumption.py  analysis: food consumption, control vs. opto
    behavior_parameters/
        analyzer.py               shared Analyzer base class (control/opto
                                   window selection)
        anticipatory_licking.py   analysis: anticipatory licks (cue window)
        latency.py                analysis: latency to first water lick
        latency_food.py           analysis: latency to eating (DLC-based)
        licks_5_sec.py            analysis: licks 0-5s from cue offset
        licks_full_trial.py       analysis: licks from cue offset to end of trial
```

## core/ vs analysis/

`core/` holds the shared framework every analysis script builds on: mouse/day
metadata, the raw MonkeyLogic signal codes, and the trial classification codes.
Nothing in `core/` runs an analysis by itself.

`analysis/` holds everything that actually does something with that data.
Within it:
- **`preprocessing/`** (`analyzing_video.py`, `create_day_data.py`,
  `classify_trials.py`) turns raw recordings into the per-day JSON files
  (`day_data.json`) that everything else reads via `Day.day_data()`.
- **`behavior_parameters/`** groups analyses of a specific behavioral measure
  (anticipatory licking, latency, lick counts in various windows), built on the
  shared `Analyzer` class for control/opto window selection.
- The remaining top-level scripts (`bw_comparison.py`,
  `compare_water_consumption.py`, `compare_food_consumption.py`) are simpler,
  self-contained consumption comparisons that don't use `Analyzer`.

## Running

All scripts import `core` as a top-level package, so run them as modules from
the `behavior_bilateral_inhibition/` folder, e.g.:

```
python -m analysis.preprocessing.create_day_data
```

## Running order

Everything in `analysis/preprocessing/` must run before any analysis script,
in this order:

1. **`create_day_data.py`** - parses raw MonkeyLogic `.mat` files per run,
   downsamples and aligns signals to trials, saves `day_data.json` per day.
2. **`analyzing_video.py`** - tracks pellet position from the video for each
   run, detects the grab ("increase") frame. Only needed for food-trial
   classification.
3. **`classify_trials.py`** - combines the beam-break/lick signals from step 1
   with the pellet-tracking data from step 2 to classify every trial, and
   saves `'trials_type'` back into `day_data.json`.

Once that's done, any analysis script (top-level or in
`behavior_parameters/`) can be run independently, in any order - each loads
a mouse's days via `Mouse`/`Day` and reads whatever fields it needs from
`day_data.json`.

## Notes

- Mouse list, raw file paths, and constants live in `core/configurations.py`
  - the network path there is a placeholder; update it for your own setup.
- Statistical tests throughout are one-tailed paired t-tests (control vs.
  opto), matching the directional hypothesis of these experiments - except for
  body weight (`bw_comparison.py`), which is two-tailed.