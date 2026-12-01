# behavior/

Turns the ThorSync recording and the DLC tracking of one day into a trial type
per trial: what the mouse was offered, and what it did about it.

Three steps, run in order. Each reads the inputs dictionary the one before it
wrote and saves it back, so the dictionary of a run grows as it goes.

## Files

| file | what it does |
|---|---|
| `process_sync_inputs.py` | Reads the ThorSync recording. Finds the frames, the cues, the licks and the beam breaks, cuts them into trials, writes one inputs dictionary per run. |
| `process_pellet_position.py` | Reads the DLC tracking of the behaviour video. Adds the pellet position per trial, and the moment the mouse raised it, to the same dictionaries. |
| `classify_trials.py` | Decides what happened in each trial, and saves the figures for checking it. |
| `behavior_analyzer.py` | The helpers more than one of the three uses. No `main()`. |
| `behavior_visualizer.py` | The figures `classify_trials.py` saves. No `main()`. |

## How a trial gets its type

The cue says what the trial offered. Everything else says what the mouse did.
Anything that does not fit one of the stories is marked a problem rather than
guessed at.

On a light session the cues are first turned into their regular equivalents, so
that the same rules decide the outcome whether the light was on or not, and the
light state is put back afterwards. Both of those steps live in
`core/main_analyzer.py`.

## Checking it

`classify_trials.py` saves two kinds of figure into the day's `figures` folder:
every input along the whole run, and one figure per trial type holding only the
trials of that type. A type collecting the wrong trials shows up as an input
that does not match the rest of them.
