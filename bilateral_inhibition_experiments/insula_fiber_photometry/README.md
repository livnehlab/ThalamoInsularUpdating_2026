# Fiber Photometry Analysis

Compares fiber photometry signal (control vs. opto) across injection/hunger
conditions. During bilateral optogenetic inhibition (Thalamus -> InsCtx axons).

## Structure

```
configurations.py           per-mouse recording days for each condition and paths

data_import.py              third-party (Thomas Akam, GPL v3) - reads raw
                            pyPhotometry .ppd files. Not modified beyond
                            documentation - treat as a stable dependency,
                            not project code.

process_photometry_data.py  preprocessing pipeline: denoise ->
                            correct photobleaching -> motion correction.
                            Not run standalone - called per day by
                            summary.py and example_line_plot.py.

summary.py                  analysis entry point: ComparePhotometry class
                            (per-mouse, per-condition delta: test window minus
                            baseline window of the z-scored signal) +
                            summary() (group comparison plot) + main()

example_line_plot.py        example traces around the injection, control vs.
                            opto, for one mouse per injection (Figure 1k)
```

## Running

Run the scripts from the `insula_fiber_photometry/` folder, e.g.:

```
python summary.py
```

Each script imports and calls `process_photometry_data.py`'s pipeline
internally, per mouse/day, directly from the raw `.ppd` files - there's no
separate preprocessing step to run first.

## Notes

- Mouse/condition/day data lives in `configurations.py`; condition names
  (`NaCl`, `CCK`, `Exe4`, `saline`, `hunger`) match folder names under
  `BASE_PATH`.
- Statistical tests are one-tailed paired t-tests.
