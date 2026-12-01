# Consumption Onsets

Finds when a mouse actually consumed, rather than when the reward was given.
Each script reads a week's trials and works out, per trial, the frame the mouse
first licked, the frame it took the reward, and where that applies the frame it
stopped. The results are saved as one dictionary per week, for the analysis
scripts to read.

## Structure

```
consumption_dicts/
    consumption_dict_needs.py             the needs week, every day, water and
                                          food together
    consumption_dict_opto_water.py        the opto water week
    consumption_dict_opto_food.py         the opto food week
    consumption_dict_cell_types_water.py  the cell types week, water day only
    consumption_dict_cell_types_food.py   the cell types week, food day only
```

One script per experiment, and for the cell types week one per reward, since
that week keeps water and food on separate days. They share no code: each reads
its own week and writes its own file.

## What each one writes

| script | week | saves |
| --- | --- | --- |
| `consumption_dict_needs.py` | needs | `rewards_indexes_onsets.npy` |
| `consumption_dict_opto_water.py` | opto water | `water_licks_onsets.npy` |
| `consumption_dict_opto_food.py` | opto food | `food_consumption_onsets.npy` |
| `consumption_dict_cell_types_water.py` | cell types | `licks_onsets.npy` |
| `consumption_dict_cell_types_food.py` | cell types | `food_onsets.npy` |

Every file lands in the week's data folder, keyed by day where the script covers
more than one.

## Water and food are dated differently

Water is dated from the licks: the first lick after the reward was due, and for
the two lick scripts also the first lick after the cue and the end of the
drinking bout. The
bout ends at the first gap between licks longer than `bouts_gap`, which is taken
from the licking rate of the first trials of the day and then reused for the
omission and surprise trials, where the mouse licks less.

Food is dated from the pellet: `MainAnalyzer.load_increase` gives the frame the
pellet was taken, and an omission trial, which has no pellet to take, falls back
to the first lick after the reward was due.

## Inputs

Every script reads the day's `combined_data.npy` through `load_data_dict`, for
the trial classification and the licks.

`consumption_dict_opto_water.py` is the exception: it goes back to each run's
raw sync recording for the licks. The saved ones were downsampled to the 15 Hz
of the recording, which is slow enough that two separate licks can land in the
same frame and read as one. The first run works them out from the raw channel
and saves them next to the day as `individual_water_licks.npy`; later runs read
that file instead.
