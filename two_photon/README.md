# two_photon

Analysis code for the two-photon imaging experiments of the paper.

## Experiments

Every mouse in `core/config.py` lists the weeks and days of the experiments it
took part in. Scripts select a week by its key:

| key | experiment | main folders |
| --- | --- | --- |
| `needs` | water and food under thirst and hunger | `water_food/`, `behavior/` |
| `opto_water`, `opto_food` | water or food consumption with optogenetic inhibition | `opto_thalamus/`, `satiation/` |
| `opto_no_behavior` | optogenetic inhibition without behaviour | `opto_thalamus/no_behavior/` |
| `cell_types` | rewarded, omission and surprise trials on a thirsty and a hungry day | `responses_types/` |

`axes/`, `manifold/` and `topography/` work across several experiments.

Days ending in `a` / `b` are separate sessions recorded on the same date.

## Structure

```
two_photon/
├── core/                    mice, days and weeks as objects; shared analysis and plotting steps
└── analysis/
    ├── pre_processing/      raw recordings -> combined_data.npy per day
    ├── consumption_dicts/   when the mouse actually consumed, per trial, per week
    ├── behavior/            licking and reward events of the needs week
    ├── water_food/          water against food responses, across days and weeks
    ├── opto_thalamus/       what the optogenetic inhibition does to the responses
    ├── satiation/           whether the change over a day follows satiation or behaviour
    ├── responses_types/     cell types from rewarded, omission and surprise responses
    ├── axes/                start-to-end axes of each session in population activity
    ├── manifold/            low-dimensional manifolds of the population activity
    └── topography/          where the cells sit, in one frame anchored on bregma
```

Each analysis folder has its own README with its scripts, their order and their inputs.

## Order

1. `pre_processing/`, per day: behaviour and cells, then `combine_day_data.py`.
   See `pre_processing/analysis_order.txt`.
2. `consumption_dicts/`, per week.
3. The response dictionaries of each experiment:
   `water_food/mean_responses_dict/`, `opto_thalamus/mean_responses_dict/`, and
   the `classification/` steps of `responses_types/`.
4. The analyses, in the order their own README gives.

## Running

Run every script as a module from inside `two_photon/`, so that `core` and
`analysis` import by their full paths.

Before running anything, point the three paths at the top of `core/config.py`
(`BASE_PATH`, `RESULTS_PATH`, `MANIFOLD_PATH`) at the local data, figures and
manifold-data folders.

Scripts that use `MainAnalyzer.min_max_normalization` open a process pool, so
they keep their entry point under `if __name__ == '__main__':`.

## Requirements

Python 3 with `numpy`, `scipy`, `pandas`, `matplotlib`, `seaborn`,
`scikit-learn`, `statsmodels`, `matplotlib-venn` and `xmltodict`.
Preprocessing also uses `opencv-python` and `facemap`, and the outputs of
suite2p, CellReg and DeepLabCut.
