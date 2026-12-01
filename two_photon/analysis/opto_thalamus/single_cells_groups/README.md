# Single Cells Groups

What the light does to single cells, rather than to the population. Over a day a cell's
reward response gets stronger, weaker, flips sign, or stays put; each script puts every
cell in one of those groups and asks whether the opto day looks like the two control days.
The window is taken twice, once right after the light comes on and once after it ends.
Only cells that respond at all are classified.

## Structure

```
single_cells_groups/
    single_cells_analyzer.py        shared: the trial windows, the groups, the thresholds
    single_cells_summary.py         the main figures, cells the two control days agree on
    percent_groups_per_day.py       each control day on its own, no agreement required
    less_strict_classification.py   the same, under a deliberately lower bar for a change
    overlap_stabilize_destabilize.py  whether the cells the light affected most are the same ones
    delta_histogram.py              every cell's change as a histogram per day, no grouping and no agreement check
```

## Order

All of them read `dict_mean_responses_per_trial.npy` and the onset dictionaries, so
`mean_responses_dict/` has to be built first. Beyond that they are independent of each
other and can be run in any order.

`single_cells_summary.py` also loads the recorded traces, for the line plots; the other
four work off the saved responses alone.

The windows and the group thresholds live in `single_cells_analyzer.py`, so changing one
there changes every script that uses it. Two deliberate exceptions are kept local:
`less_strict_classification.py` drops the minimum absolute delta, and
`overlap_stabilize_destabilize.py` measures responsiveness over the plain ends of the day
instead of the shared window.

`delta_histogram.py` uses the windows but not the groups. Its delta is signed so that 0 is
no change, above 0 a stronger response and below 0 a weaker one, for excited and inhibited
cells alike, and a flip of sign lands among the weakest. It is drawn for all cells.
