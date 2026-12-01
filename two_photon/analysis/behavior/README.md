# Behavior (2-Photon) Analysis

Looks at what the mouse did rather than at its cells. Takes the licking and the
reward events of the needs week and asks whether the mouse anticipated
the reward, and what that looked like trial by trial.

## Structure

```
behavior/
    anticipatory_licking_bars.py  lick rate before the reward arrives, pooled
                                  over mice
    licks_rasters.py              the licks of one mouse, trial by trial
    behavior_raster.py            the reward events of one mouse, trial by trial
```

The scripts are independent of each other and can be run in any order.

## Two kinds of output

- **Bars** (`anticipatory_licking_bars.py`) reduce each mouse to one rate per
  trial type and pool them, so the comparison is across mice.
- **Rasters** (`licks_rasters.py`, `behavior_raster.py`) stay with one mouse and
  one day, a row per trial and a column per frame.
