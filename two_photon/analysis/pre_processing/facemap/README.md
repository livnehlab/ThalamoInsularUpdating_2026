# facemap/

Decomposes the motion of the mouse's face into its components, run by run,
using facemap.

A separate branch. Nothing in `behavior/` or `cells/` depends on it, and it can
run at any point once the videos exist.

## Files

| file | what it does |
|---|---|
| `select_video_rois.py` | Pick the crop and the ROI of each video by hand, in an OpenCV window. No `main()`, it is called by `run_facemap.py`. |
| `run_facemap.py` | Crop each video, run facemap over its ROI, leave the output beside the original video. |

## How it runs

`run_facemap.py` is the entry point and does both halves. It walks every run of
every day first and asks for the crop and the ROI of each video, then processes
all of them, several at a time.

The picking is deliberately done up front. It is the only part that needs
someone at the screen, and batching it means the processing can be left alone
once it starts.

## The local copy

facemap reads each video many times over, so the work is done against a copy on
the local disk rather than against the file on the data drive. The output and
the cropped video are moved back beside the original afterwards, and the paths
facemap wrote inside its output are rewritten to match.

Set `LOCAL_PATH` at the top of `run_facemap.py` to a folder on your own machine
before running.
