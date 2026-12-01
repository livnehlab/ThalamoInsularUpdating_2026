# Preprocessing (2-photon + behavior)

Turns the raw recordings of one day into a single `combined_data.npy`: the
activity of every cell, cut into trials, next to what the mouse did in each of
those trials.

Two tracks run independently and meet at the end. `cells/` takes the suite2p
output through alignment across days and normalization.
`behavior/` takes the ThorSync recording and the DLC tracking through to a
trial type per trial. `combine_day_data.py` joins them.

`facemap/` is a separate branch. It adds face motion beside the same runs, and
nothing in the two main tracks depends on it.

## Structure

```
pre_processing/
    analysis_order.txt          the order the whole thing runs in
    combine_day_data.py         joins both tracks - last step

    behavior/
        process_sync_inputs.py      step 1 - cues, licks and beam breaks per trial
        process_pellet_position.py  step 2 - pellet position from the DLC tracking
        classify_trials.py          step 3 - a trial type per trial
        behavior_analyzer.py        helpers shared by the three
        behavior_visualizer.py      the figures classify_trials saves

    cells/
        cells_alligment.txt         the alignment procedure, with its manual steps
        align_cells.py              cells that appear on every day of the week
        normalized_cells.py         sliding window dF/F

    facemap/
        select_video_rois.py        pick the crop and ROI per video, by hand
        run_facemap.py              decompose the motion inside them
```

## The two tracks

**`cells/`** starts from suite2p and needs the whole week before it can start,
since the cells are matched across days against a reference built from all of
them. Its manual steps, and where CellReg fits in, are in
`cells/cells_alligment.txt`.

**`behavior/`** runs day by day and needs nothing but that day's recording.
Each step adds to the same inputs dictionary per run, so they run in order.

Neither track reads the other's output until `combine_day_data.py`.

## Running order

1. **`behavior/`**, in order: `process_sync_inputs.py`, then
   `process_pellet_position.py`, then `classify_trials.py`. Each reads the
   dictionary the one before it wrote.
2. **`cells/`**, in order: `align_cells.py` (three stages, with suite2p and
   CellReg run by hand in between - see `cells/cells_alligment.txt`), then
   `normalized_cells.py`, which reads the movement-artifact-cleaned activity
   (`clean_data.npy`).
3. **`combine_day_data.py`**, once both tracks are done for the day.

`facemap/` can run at any point after the videos exist.

## Notes

- Mouse paths and day lists live in `core/config.py`. Each script names the
  mice it runs on in a `MICE` constant at the top.
- Scripts import `core` and `analysis` as top-level packages, so run them as
  modules from the `two_photon/` folder, e.g.
  `python -m analysis.pre_processing.behavior.process_sync_inputs`.
- Every script is run on its own, from its `main()`. There is no single entry
  point, on purpose: most steps need something checked by hand before the next
  one is worth running.
