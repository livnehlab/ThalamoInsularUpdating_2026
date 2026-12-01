# responses_types

Scripts of the cell types experiment: every cell is recorded on a thirsty day
(water) and a hungry day (food), with rewarded, omission and surprise trials.
The `classification/` scripts compare each cell's rewarded, omission and
surprise responses and sort the cells into response types (consummatory
actions, consumption, predictions, the prediction error groups, expected
reward, no response). They save the result per mouse in the week data folder,
and every other folder plots or analyses those saved files.

## Structure

```
responses_types/
├── classification/          compare the responses, sort the cells into types, save the shared files
├── behavior/                lick rasters, and an example cell with its licks
├── heatmaps/                heatmaps of the response type groups
├── groups_summary/          group sizes and overlaps across mice
├── change_in_satiation/     how each group's responses change along the session
├── pe_normalized_by_behavior/  prediction error cells with trials matched on behaviour
└── example_single_cell_responses.py   one example cell's rewarded, omission and surprise responses
```

Each subfolder has its own README.

## Order

1. `classification/calculate_similarity_by_shape_and_amplitude.py` and
   `classification/significant_cells.py`, in any order.
2. `classification/classify_into_responses_types.py`.
3. `classification/dict_mean_response_per_trial_by_phase.py`.
4. Everything else, in any order. `behavior/licks_raster.py` needs none of the
   above.

Before all of these, `licks_onsets.npy` and `food_onsets.npy` have to exist in
the week data folder (see below).

## From outside the folder

- `core/`: the mouse and day configuration (`CELL_TYPES_MICE`,
  `cell_types_days`, `cell_types_week`), `Mouse`, `Visualizer`,
  `ExperimentConstants`, `MainAnalyzer`.
- Per day, the combined data dictionary: `cells`, `water_licks`,
  `pellet_licks`, `cues`, `trials_classification`.
- In each week data folder: `licks_onsets.npy` and `food_onsets.npy` (trial
  indexes and phase onsets of the thirsty and the hungry day), made by
  `consumption_dicts/consumption_dict_cell_types_water.py` and
  `consumption_dicts/consumption_dict_cell_types_food.py`, and
  `low_trials_reward_significance.npy`, made outside this repository.
- `pupil_trials.npy` in the day folders of the mice with face videos, and the
  chewing movements from `MainAnalyzer.find_movement_trials` in `core/`, both
  used only in `pe_normalized_by_behavior/`.
