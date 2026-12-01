import sys
from os import listdir
from os.path import join
import numpy as np
from scipy.stats import linregress
from scipy.optimize import curve_fit
from scipy.signal import medfilt

from core.configurations import *
from core.mouse import Mouse
from analysis.pre_processing.data_import import import_ppd

SPACE_BETWEEN_CUES = 200


def motion_correction(gcamp, baseline):
    slope, intercept, r_value, p_value, std_err = linregress(x=baseline, y=gcamp)
    gcamp_est_motion = intercept + slope * baseline
    gcamp_corrected = gcamp - gcamp_est_motion

    return gcamp_corrected


# The double exponential curve we are going to fit.
def double_exponential(t, const, amp_fast, amp_slow, tau_slow, tau_multiplier):
    '''Compute a double exponential function with constant offset.
    Parameters:
    t       : Time vector in seconds.
    const   : Amplitude of the constant offset.
    amp_fast: Amplitude of the fast component.
    amp_slow: Amplitude of the slow component.
    tau_slow: Time constant of slow component in seconds.
    tau_multiplier: Time constant of fast component relative to slow.
    '''
    tau_fast = tau_slow*tau_multiplier
    return const+amp_slow*np.exp(-t/tau_slow)+amp_fast*np.exp(-t/tau_fast)


def bleaching_correction(gcamp_denoised, baseline_denoised, time_seconds):
    # Fit curve to GCaMP signal.
    max_sig = np.max(gcamp_denoised)
    inital_params = [max_sig / 2, max_sig / 4, max_sig / 4, 3600, 0.1]
    bounds = ([0, 0, 0, 600, 0], [max_sig, max_sig, max_sig, 36000, 1])
    gcamp_parms, parm_cov = curve_fit(
        double_exponential, time_seconds, gcamp_denoised, p0=inital_params, bounds=bounds, maxfev=1000)
    gcamp_expfit = double_exponential(time_seconds, *gcamp_parms)

    # Fit curve to Baseline signal.
    max_sig = np.max(baseline_denoised)
    inital_params = [max_sig / 2, max_sig / 4, max_sig / 4, 3600, 0.1]
    bounds = ([0, 0, 0, 600, 0], [max_sig, max_sig, max_sig, 36000, 1])
    baseline_parms, parm_cov = curve_fit(
        double_exponential, time_seconds, baseline_denoised, p0=inital_params, bounds=bounds, maxfev=1000)
    baseline_expfit = double_exponential(time_seconds, *baseline_parms)

    gcamp_detrended = gcamp_denoised - gcamp_expfit
    baseline_detrended = baseline_denoised - baseline_expfit

    return gcamp_detrended, baseline_detrended, gcamp_expfit


def denoise(gcamp_raw, baseline_raw):
    # Median filtering to remove electrical artifact.
    gcamp_denoised = medfilt(gcamp_raw, kernel_size=5)
    baseline_denoised = medfilt(baseline_raw, kernel_size=5)

    return gcamp_denoised, baseline_denoised


def process_data(analog1, analog2, time_seconds):
    """Denoise, correct for bleaching and motion, and return % dF/F.

    No min-max normalization here - that's applied per day at analysis
    time (MainAnalyzer.min_max_trace).
    """
    gcamp_denoised, baseline_denoised = denoise(analog1, analog2)
    gcamp_corrected, baseline_corrected, gcamp_expfit = bleaching_correction(
        gcamp_denoised, baseline_denoised, time_seconds)
    motion_corrected_activity = motion_correction(gcamp_corrected, baseline_corrected)

    dff_activity = 100 * motion_corrected_activity / gcamp_expfit

    return dff_activity


def identify_cues(signals):
    signals_frames = []
    space = 50
    for i in range(1, len(signals)):
        if signals[i] == 1 and signals[i - 1] == 0 and space > SPACE_BETWEEN_CUES:
            signals_frames.append(i)
            space = 0
        else:
            space += 1
    return signals_frames


def process_photometry_data(run_path):
    photometry_path = [join(run_path, f) for f in listdir(run_path) if f.endswith('.ppd')][0]
    data = import_ppd(photometry_path, low_pass=None, high_pass=None)
    analog1 = data['analog_1']
    analog2 = data['analog_2']
    if data['sampling_rate'] != 50:
        sys.exit(f'Error: sampling rate is not 50 Hz in {photometry_path}')
    time_seconds = data['time'] / 1000
    processed_data = process_data(analog1, analog2, time_seconds)
    cues_onset = identify_cues(data['digital_1'])
    cues_with_pre = [c - data['sampling_rate'] * 2 for c in cues_onset]

    data_by_trials = [processed_data[cues_with_pre[i]: cues_with_pre[i + 1]] for i in range(len(cues_with_pre) - 1)]
    return data_by_trials


def analyze_day(day):
    data_by_trials = [process_photometry_data(p) for p in day.run_paths()]
    if len(data_by_trials) > 1:
        all_data = []
        for d in data_by_trials:
            all_data.extend(d)
    else:
        all_data = data_by_trials[0]

    save_path = join(day.path, 'photometry_data_by_trials.npy')
    np.save(save_path, {'data': all_data})

    print(f'finished analyzing {day.mouse_name} {day.name}')


def main():
    for m in ALL_MICE:
        mouse = Mouse(m)
        for day in mouse.days:
            analyze_day(day)


if __name__ == '__main__':
    main()
