# Ongoing Activity

The activity outside the trials, through the light period, on a control day against the
opto day. The two Python scripts work off the sliding window dff of the whole recording
and the light frames, not off the trial responses. The MATLAB script does the same for
the insula LFP: it compares the power spectrum before and during the light, and shows
the whole recording as spectrograms, for the opto and then the control recordings.

## Structure

```
no_behavior/
    heatmap_ongoing_activity.py  every cell over the recording, as a heatmap
    plot_example_cell.py         one example cell over the recording
    LFP_analysis.m               insula LFP: power spectra before and during the light,
                                 spectrograms, and paired t-tests across mice of the
                                 gamma, theta and 10-50 Hz power
```

## Order

Independent of each other and of the rest of `opto_thalamus/`. The two Python scripts
read `opto_data/opto_frames.npy` of each day for the light period. `LFP_analysis.m`
reads the `.abf` recordings directly, finds the light period from their trigger channel,
and needs `abfload` and `shadedErrorBar` on the MATLAB path.
