# axes/water_food

Hunger and thirst week: builds the water axis (day 2, start to end) and the food
axis (day 4, start of session a to start of session b, when the mouse is
satiated but still engaged). Compares the two axes, projects each day onto the
other day's axis, and compares these measures with the same ones in the
optogenetic inhibition weeks.

## Structure

```
water_food/
├── define_axes_water_food.py                      step 2: water axis (day 2) and food axis (day 4)
├── corr_between_axes.py                           correlation between two axes, three groups
├── both_rewards_deltas.py                         day 1 on the water axis, day 3 on the food axis, vs optogenetic weeks
├── hunger_thirst_across_days_deltas.py            each day along the other day's axis, four groups
├── hunger_thirst_across_days_plotlines_2d.py      per-mouse trajectory of two days in the plane of two axes
├── heatmap_iti.py                                 ITI activity of two days as a heatmap per mouse, cells sorted by change
└── reward_response_to_ongoing_activity_correlation.py
                                                    cell reward response vs change in ITI activity, days 2 and 4
```

## Build order

1. `../create_iti_dict.py` for the hunger and thirst week.
2. `define_axes_water_food.py`.
3. `../create_dict_dot_product.py` for the hunger and thirst week.
4. The same three steps for the optogenetic inhibition weeks (see
   `../thalamus_inhibition/`), for the scripts that compare with them:
   `corr_between_axes.py`, `both_rewards_deltas.py`,
   `hunger_thirst_across_days_deltas.py`,
   `hunger_thirst_across_days_plotlines_2d.py` and `heatmap_iti.py`.
5. The analysis scripts, in any order.

## From outside this folder

- The files built in steps 1–3, and `../axes_analyzer.py` for the scripts that
  import it (all but `corr_between_axes.py`, `heatmap_iti.py` and
  `reward_response_to_ongoing_activity_correlation.py`).
- `core/` (see `../README.md`).
- `dict_mean_responses.npy` in the hunger and thirst week folder, for
  `reward_response_to_ongoing_activity_correlation.py`.