# Dopamine (Fiber Photometry + Behavior) Analysis

Combines fiber photometry (dopamine signal) with MonkeyLogic behavior and
DLC-based video tracking, across a 4-day protocol per mouse (regular water day,
two "both" days, regular food day), to analyze cue, reward, omission, and
surprise responses.

## Structure

```
core/
    processor.py          raw cue signal codes, trial classification codes,
                          and general constants (sec_hz, cue_duration,
                          sec_pre_trial) - base class for Day and every
                          analysis class
    configurations.py     mouse paths/days, base paths, ALL_MICE
    mouse.py              Mouse class - loads a mouse's Day objects
    day.py                Day class - loads combined_data.npy, lists run
                          folders (sorted numerically)
    main_analyzer.py      MainAnalyzer(Processor) - min-max normalization
                          (min_max_trace) and cue/pre-trial frame counts

analysis/pre_processing/
    data_import.py              third-party (Thomas Akam, GPL v3) - reads raw
                                pyPhotometry .ppd files
    process_photometry_data.py  raw photometry -> denoised, bleaching- and
                                motion-corrected % dF/F per trial. Saves
                                photometry_data_by_trials.npy per day.
    process_behavior_data.py    raw MonkeyLogic .mat -> cues, licks, beam
                                breaks per trial. No trial classification here.
                                Saves behavioral_data.npy per day.
    trials_classification.py    DLC-based pellet position tracking (per run) +
                                trial classification (drank/not_drank/ate/
                                not_ate/neutral/omission/surprise/problem) +
                                food/water reward timing + DLC-based pellet
                                licks. Re-saves behavioral_data.npy with
                                'classification', 'food_reward_timing',
                                'water_reward_timing' and 'licks_pellet_dlc'
                                added.
    combine_data.py             merges photometry_data_by_trials.npy +
                                behavioral_data.npy into combined_data.npy per
                                day - the file every comparison script reads.

analysis/comparison/
    per_need_cue_responses.py    cue response (drank/ate/neutral), within-day
    single_mouse_plots.py        cue response traces, within-day
    water_food_comparison.py     drank vs. ate response, across days
    reward_omission_surprise.py  reward/omission/surprise response peaks,
                                 per condition, across days
```

## core/ vs analysis/

`core/` is the shared framework: `Processor` holds every constant (raw signal
codes, trial classification codes, general timing constants) that the rest of
the project builds on, `Mouse`/`Day` handle loading a mouse's data, and
`MainAnalyzer` holds the shared normalization.

`analysis/` is split into two stages:
- **`pre_processing/`** turns raw recordings (photometry `.ppd`, MonkeyLogic
  `.mat`, DLC tracking outputs) into one `combined_data.npy` per day - this is
  the file every comparison script actually reads.
- **`comparison/`** does the actual statistics and plotting, each script
  answering a different question about the data in `combined_data.npy`.

## Running

All scripts import `core` as a top-level package, so run them as modules from
the `dopamine_experiment/` folder, e.g.:

```
python -m analysis.pre_processing.process_photometry_data
```

## Running order

Preprocessing must run in this order, since each step's output feeds the next:

1. **`process_photometry_data.py`** and **`process_behavior_data.py`** - can
   run in either order, independent of each other.
2. **`trials_classification.py`** - needs `process_behavior_data.py`'s output
   (`behavioral_data.npy`, for cues/licks/beam-breaks) plus each run folder's
   DLC tracking outputs (`positions.npy`, `video_height.npy`,
   `cue_array.npy`), which are produced by a separate DLC step not included
   here. Runs with water trials only have no video and need only
   `cue_array.npy`. Re-saves `behavioral_data.npy` with trial classification
   added.
3. **`combine_data.py`** - needs both `photometry_data_by_trials.npy` (from
   step 1) and the now-classified `behavioral_data.npy` (from step 2);
   produces `combined_data.npy`.

Once `combined_data.npy` exists for a day, any script in
`analysis/comparison/` can be run independently, in any order.

## Notes

- Mouse list and raw data paths live in `core/configurations.py` - update the
  placeholder network paths for your own setup.
- Statistical tests throughout are paired t-tests, Holm-Bonferroni corrected
  where multiple comparisons are made.
