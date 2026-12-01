# core

The framework every analysis script builds on. Describes the dataset (which mice,
which days, where they live on disk) and wraps it in objects: a mouse, its
recording days and their runs, each knowing its own frame rate, cue codes and
recording flags. Also holds the analysis and plotting steps shared by the
scripts. Nothing here produces results on its own.

## Structure

```
core/
├── config.py                root paths, the mouse registry and the mouse groups
├── experiment_constants.py  ExperimentConstants: cue codes, trial classification
│                            codes and trial timing; the base class of the rest
├── metadata.py              Metadata: the recording flags of a session, read from
│                            marker files in its folder
├── mouse.py                 Mouse: one mouse, its Day objects and optionally its Week
├── day.py                   Day: one recording day, its runs, frame rate, cue codes
│                            and data files
├── week.py                  Week: the folder grouping the days of a week, used like a Day
├── run.py                   Run: one recording run inside a day, its cues and flags
├── main_analyzer.py         MainAnalyzer: shared analysis steps (normalization, opto
│                            trial conversions, increases, cell images, orofacial
│                            movements)
└── visualizer.py            Visualizer: shared plotting helpers
```

Classes inherit `ExperimentConstants` -> `Day` -> `Week`. `Run`, `MainAnalyzer`
and `Visualizer` inherit `ExperimentConstants` directly. `Mouse` and `Metadata`
inherit nothing.

## How it is used

There is nothing to build. A script imports `config.py` with `*`, loops over one
of its mouse groups, and builds a `Mouse` from the days and week of one
experiment:

```python
from core.config import *
from core.mouse import Mouse

for mouse_dict in OPTO_MICE:
    mouse = Mouse(mouse_dict, mouse_dict['opto_water_days'], mouse_dict['opto_water_week'])
    for day in mouse.days:
        day_data = day.load_data_dict()
```

Each `Day` builds its own `MainAnalyzer` (`day.main_analyzer`). Classes that plot
inherit from `Visualizer`.

`MainAnalyzer.min_max_normalization` opens a process pool, so a script calling it
has to guard its entry point with `if __name__ == '__main__':`.

## From outside this folder

Everything `core/` reads comes from the data folders on disk, produced by
`analysis/pre_processing/`:

- per day, the raw `run*` folders with their `Experiment.xml` and raw image file
- per day, a data folder holding:
  - the suite2p output (`suite2p/plane0`: `stat.npy`, `iscell_final.npy`,
    `ops.npy`)
  - one subfolder per run, with its `<run>_inputs_dict.npy`, MonkeyLogic `.mat`
    file and facemap output (`*_facemap_proc.npy`)
  - the combined data dictionary, `<mouse>_<day>_combined_data.npy`
  - the marker files of the recording flags, such as `_light` or `_nocamera`
- per week, a data folder holding the suite2p output of the whole week and the
  processed files the scripts save there

The three paths at the top of `config.py` are placeholders and have to be pointed
at the local data, results and manifold-data folders.
