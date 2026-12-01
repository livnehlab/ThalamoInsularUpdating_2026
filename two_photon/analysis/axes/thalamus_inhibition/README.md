# axes/thalamus_inhibition

Water and food optogenetic inhibition weeks: builds one axis per day, projects
the days onto the day-2 axis, and measures how far each day moves across the
light period. The opto day (day 3) is compared against the first control day.

## Structure

```
thalamus_inhibition/
├── define_axes_opto.py              step 2: one axis per day; REWARD chooses the water or the food week
├── plot_projection_day2_axes.py     days 1-3 on the day-2 axis, light onset and offset marked
└── delta_day2_projection.py         movement on the day-2 axis across the light period; summary across mice
```

On food days, sessions a and b are combined to build the axis: its start comes
from session a, its end from the start of session b. The projection dictionary
holds both sessions; the scripts here use session a only.

## Build order

For each of the water and the food week:

1. `../create_iti_dict.py`
2. `define_axes_opto.py` (with `REWARD` set)
3. `../create_dict_dot_product.py`
4. `plot_projection_day2_axes.py` and `delta_day2_projection.py`, which run both
   weeks.

Steps 1 and 3 take the week from `DAYS` / `WEEK` at the top of the script.

## From outside this folder

- `../axes_analyzer.py` and the files built in steps 1–3.
- `core/` (see `../README.md`), including the light-trial classification codes
  and their conversion back to regular trials in `MainAnalyzer`.