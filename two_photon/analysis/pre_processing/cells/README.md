# cells/

Takes the suite2p output of a whole week through to normalized activity per
run: the same cells, in the same order, on every day.

Unlike `behavior/`, this cannot run day by day. The cells are matched against a
reference built from every day of the week at once, so the whole week has to be
recorded before any of it starts.

## Files

| file | what it does |
|---|---|
| `align_cells.py` | Finds the cells that appear on every day of the week and puts every day into the same cell order. Three stages, with CellReg run by hand in between. See `cells_alligment.txt`. |
| `normalized_cells.py` | Sliding window dF/F, one file per run. Reads the movement-artifact-cleaned activity (`clean_data.npy`), not the raw suite2p output. |

## Order

`align_cells.py`, then `normalized_cells.py`.

The alignment itself has manual steps in the middle of it, and they are the
part worth being careful about. `cells_alligment.txt` walks through them.

## A note on the cell order

After `align_cells.py` stage 3, every day's `F_reindex.npy`, `Fneu_reindex.npy`
and `iscell_relevant_cells.npy` are indexed against the same cell order. Everything downstream
assumes it. A mistake there does not raise anything, it just reads one cell's
activity as another's, so the check at the end of stage 3 is not optional.
