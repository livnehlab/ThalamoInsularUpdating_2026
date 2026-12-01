import numpy as np
from scipy.stats import linregress
from scipy.optimize import curve_fit
from scipy.signal import butter, filtfilt, medfilt


def motion_correction(gcamp, baseline):
    """Remove motion artifact from the GCaMP signal by regressing it against
    the isosbestic baseline signal and subtracting the fitted component."""
    slope, intercept, r_value, p_value, std_err = linregress(x=baseline, y=gcamp)
    gcamp_est_motion = intercept + slope * baseline
    gcamp_corrected = gcamp - gcamp_est_motion
    return gcamp_corrected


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
    """Fit and remove photobleaching decay (double exponential) from both
    the GCaMP and baseline signals."""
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


def low_pass_filter(data, sampling_rate=40, cutoff_freq=0.1):
    """4th-order zero-phase Butterworth low-pass filter."""
    nyquist = sampling_rate / 2  # 20 Hz
    normal_cutoff = cutoff_freq / nyquist

    # 4th order Butterworth low-pass filter
    b, a = butter(4, normal_cutoff, btype='low', analog=False)

    # Zero-phase filtering (no time shift)
    data_denoised = filtfilt(b, a, data)
    return data_denoised


def denoise(gcamp_raw, baseline_raw):
    """Median-filter (remove electrical artifact) then low-pass filter both
    the GCaMP and baseline signals."""
    # Median filtering to remove electrical artifact.
    gcamp_denoised = medfilt(gcamp_raw, kernel_size=5)
    baseline_denoised = medfilt(baseline_raw, kernel_size=5)

    gcamp_filtered = low_pass_filter(gcamp_denoised)
    baseline_filtered = low_pass_filter(baseline_denoised)

    return gcamp_filtered, baseline_filtered


def process_data(analog1, analog2, time_seconds, correct_bleaching=True, motion=False):
    """Run the full pipeline (denoise, optionally bleaching-correct,
    optionally motion-correct) on a pair of raw signals."""
    gcamp, baseline = denoise(analog1, analog2)
    if correct_bleaching:
        gcamp, baseline, gcamp_expfit = bleaching_correction(gcamp, baseline, time_seconds)
    if motion:
        return motion_correction(gcamp, baseline)
    return gcamp, baseline


def process_photometry_data(data, correct_bleaching=True, motion=False):
    """Entry point: run process_data on a data dict from import_ppd
    (data_import.py), using its 'analog_1'/'analog_2'/'time' fields."""
    analog1 = data['analog_1']
    analog2 = data['analog_2']
    time_seconds = data['time'][:len(analog1)] / 1000
    processed_data = process_data(analog1, analog2, time_seconds, correct_bleaching, motion)
    return processed_data
