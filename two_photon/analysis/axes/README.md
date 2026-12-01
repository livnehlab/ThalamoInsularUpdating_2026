# axes

Defines, for each session, an axis in population activity: the direction from
the start to the end of the session, taken from the inter-trial intervals (ITIs)
of clean neutral trials (no licking at their end). Projects the ITI activity of
every day onto these axes, and measures and plots how far days move along their
own axis and along the axes of other days.

## Structure

```
axes/
├── axes_analyzer.py                 shared helpers: trial selection, ITIs, axes, projections
├── create_iti_dict.py               step 1: ITI activity of every day of a week
├── create_dict_dot_product.py       step 3: projection of every day onto the axes of the week
├── visualize_heatmap_axis.py        ITI heatmap of day 2 with its projection (water consumption week with optogenetic inhibition)
├── day_length.py                    duration in minutes of every day of the hunger and thirst week, up to its last axis trial
├── water_food/                      hunger and thirst week, and comparisons with the optogenetic inhibition weeks
│   └── README.md
└── thalamus_inhibition/             optogenetic inhibition weeks
    └── README.md
```

## Build order

Each step is run once per week (the hunger and thirst week, the water
consumption week with optogenetic inhibition, the food consumption week with
optogenetic inhibition) by setting `DAYS` / `WEEK` (or `REWARD`) at the top of
the script.

1. `create_iti_dict.py` → `<mouse>_iti_dict.npy`
2. The axes of the week (independent of step 1):
   - hunger and thirst week: `water_food/define_axes_water_food.py`
   - optogenetic inhibition weeks: `thalamus_inhibition/define_axes_opto.py`

   → `axes_vector_neutral.npy`
3. `create_dict_dot_product.py` → `<mouse>_dot_products_dict.npy`
4. Any of the plotting scripts, and `day_length.py` (which reads the
   projection dictionary of the week).

All intermediate files are saved in the `axes` folder inside the week's data
folder. Figures go under `RESULTS_PATH`.

## From outside this folder

- `core/`: `Mouse`, `Day`, `Run`, `MainAnalyzer`, `ExperimentConstants`, and the
  mouse registry and paths in `config.py`.
- Each day's combined data dictionary (`Day.load_data_dict()`): cues, trial
  classification, cell activity per trial, water and pellet licks.
- `dict_mean_responses.npy` in the hunger and thirst week folder, used only by
  `water_food/reward_response_to_ongoing_activity_correlation.py`.
