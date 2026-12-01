# groups_summary

Descriptive summaries of the response type groups across mice: how big they
are, how the two major groups overlap, how many cells keep their group from the
thirsty to the hungry day, and how the prediction error cells split between
omission and surprise.

## Structure

```
groups_summary/
├── major_groups_summary.py               consummatory action and prediction cells: bar plot and Venn diagram
├── responses_types_quantification.py     group sizes: one figure for the main groups, one for the prediction error groups
├── venn_overlap_classification.py        cells in each group on the thirsty day, the hungry day or both
└── pecent_omission_surprise_in_pe.py     share of omission and surprise prediction errors in each prediction error group
```

## Order

All read `cell_types_classification.npy`, so they run after `classification/`,
in any order.
