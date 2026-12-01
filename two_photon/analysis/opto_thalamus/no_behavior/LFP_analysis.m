% LFP analysis of the insula recordings, with and without optogenetic light.
%
% Runs the opto and then the control recordings. For every recording, the
% LFP (channel 1) is split by the light trigger (channel 2) into the period
% before the light, the whole light period, its first EARLY_LIGHT_MIN minutes
% and the rest of it. Each period is downsampled, cleaned of the 50 Hz hum
% and band-pass filtered, and its power spectrum is computed. The whole
% recording is also shown as spectrograms in 1-minute bins. For every
% condition, the mean spectra before and during the light are plotted, and
% the power in the gamma, theta and 10-50 Hz bands is compared with paired
% t-tests across mice.
%
% Needs abfload and shadedErrorBar on the MATLAB path.

clc
clear
close all

DATA_PATH = '...\Insula LFP';
RESULTS_PATH = '...\figures\insula_lfp';

CONDITIONS = struct( ...
    'name', {'opto', 'control'}, ...
    'files', {{fullfile(DATA_PATH, '20260119', '2026_01_19_0000.abf'), ...
               fullfile(DATA_PATH, '20260119', '2026_01_19_0002.abf'), ...
               fullfile(DATA_PATH, '20260119', '2026_01_19_0003.abf'), ...
               fullfile(DATA_PATH, '20260119', '2026_01_19_0004.abf')}, ...
              {fullfile(DATA_PATH, '20260125', '2026_01_25_0000.abf'), ...
               fullfile(DATA_PATH, '20260125', '2026_01_25_0001.abf'), ...
               fullfile(DATA_PATH, '20260125', '2026_01_25_0002.abf')}});

P.fs = 20000;
P.dfs = 250;
P.light_threshold = 3;
P.early_light_min = 5;
P.notch_hz = 50;
P.notch_bw_spectrum = 0.5;
P.notch_bw_spectrogram = 4;
P.bandpass_hz = [0.1 100];
P.filter_order = 4;
P.spectrogram_bin_sec = 60;
P.spectrogram_sigma = [2 4];
P.spectrum_smooth = 15;
P.bands = struct('name', {'Gamma', 'Theta', 'Mid'}, 'range', {[30 100], [4 10], [10 50]});

for c = 1:numel(CONDITIONS)
    condition = CONDITIONS(c);
    mice = struct([]);
    for m = 1:numel(condition.files)
        [~, recording_name] = fileparts(condition.files{m});
        save_prefix = fullfile(RESULTS_PATH, condition.name, recording_name);
        spectra = analyze_recording(condition.files{m}, P, save_prefix);
        if isempty(mice)
            mice = spectra;
        else
            mice(m) = spectra;
        end
        fprintf('finished %s %s\n', condition.name, recording_name);
    end
    summarize_condition(mice, condition.name, P, fullfile(RESULTS_PATH, condition.name));
end


function spectra = analyze_recording(file, P, save_prefix)
% Power spectra of the four periods of one recording, its spectrum figure
% and its spectrograms.
a = abfload(file);
light_onset = find(diff(a(:, 2)) > P.light_threshold, 1, 'first');
light_offset = find(diff(a(:, 2)) < -P.light_threshold, 1, 'last');
early_end = light_onset + P.early_light_min * 60 * P.fs;

names = {'pre', 'opto', 'upto5min_opto', 'after5min_opto'};
periods = {a(1:light_onset - 1, 1)', a(light_onset:light_offset, 1)', ...
           a(light_onset:early_end, 1)', a(early_end:light_offset, 1)'};
for k = 1:numel(periods)
    signal = filter_lfp(downsample_lfp(periods{k}, P), P, P.notch_bw_spectrum);
    [pxx, f] = pwelch(signal, P.dfs, P.dfs / 2, P.dfs, P.dfs);
    spectra.(['f_' names{k}]) = f;
    spectra.(['pow_db_' names{k}]) = 10 * log10(pxx);
end

fig = figure;
plot(spectra.f_pre, spectra.pow_db_pre, 'LineWidth', 1.5); hold on;
plot(spectra.f_opto, spectra.pow_db_opto, 'LineWidth', 1.5);
grid on;
xlabel('Frequency (Hz)');
ylabel('Power/Frequency (dB/Hz)');
title('Power Spectrum with 1 Hz Bins (Welch Method)');
legend('pre', 'opto');
xlim([2 80]);
saveas(fig, [save_prefix '_spectrum.jpg']);
close(fig);

plot_spectrograms(a(:, 1)', P, save_prefix);
end


function x = downsample_lfp(x, P)
% Downsample from P.fs to P.dfs by averaging blocks of consecutive samples,
% ignoring missing values. An incomplete last block is dropped.
bin = P.fs / P.dfs;
n = floor(numel(x) / bin) * bin;
x = mean(reshape(x(1:n), bin, []), 1, 'omitnan')';
end


function x = filter_lfp(x, P, notch_bw)
% Remove the 50 Hz hum with a notch of width notch_bw, then band-pass filter.
% filtfilt runs each filter forward and backward, so no phase shift is added.
w0 = P.notch_hz / (P.dfs / 2);
[b_notch, a_notch] = iirnotch(w0, notch_bw / (P.dfs / 2));
x = filtfilt(b_notch, a_notch, x);
[sos, g] = butter(P.filter_order, P.bandpass_hz / (P.dfs / 2), 'bandpass');
x = filtfilt(sos, g, x);
end


function plot_spectrograms(raw, P, save_prefix)
% Notch check, spectrogram, z-scored spectrogram and smoothed z-scored
% spectrogram of a whole recording, in 1-minute bins.
signal = downsample_lfp(raw, P);
w0 = P.notch_hz / (P.dfs / 2);
[b_notch, a_notch] = iirnotch(w0, P.notch_bw_spectrogram / (P.dfs / 2));
no_hum = filtfilt(b_notch, a_notch, signal);

[pxx, f] = pwelch(no_hum, P.dfs, P.dfs / 2, P.dfs, P.dfs);
fig = figure;
plot(f, 10 * log10(pxx));
xlim([40 60]);
grid on;
title('Verification of 50 Hz Notch');
xlabel('Frequency (Hz)'); ylabel('dB');
saveas(fig, [save_prefix '_notch_check.jpg']);
close(fig);

[sos, g] = butter(P.filter_order, P.bandpass_hz / (P.dfs / 2), 'bandpass');
filtered = filtfilt(sos, g, no_hum);
[~, f, t, p] = spectrogram(filtered, P.spectrogram_bin_sec * P.dfs, 0, P.dfs, P.dfs);
t_minutes = t / 60;

fig = figure('Color', 'w');
imagesc(t_minutes, f, 10 * log10(p));
axis xy; colormap('turbo'); cb = colorbar;
ylabel(cb, 'Power/Frequency (dB/Hz)');
xlabel('Time (minutes)');
ylabel('Frequency (Hz)');
title('LFP Spectrogram (1-min Time Bins, 1-Hz Freq Bins)');
ylim([1 100]);
saveas(fig, [save_prefix '_spectrogram.jpg']);
close(fig);

p_zscored = (p - mean(p, 2)) ./ std(p, 0, 2);
fig = figure;
imagesc(t_minutes, f, p_zscored);
axis xy; colormap('turbo'); cb = colorbar;
ylabel(cb, 'Power (Z-score)');
title('Z-scored Spectrogram (Whitened)');
ylim([0.1 100]); caxis([-1 8]);
saveas(fig, [save_prefix '_spectrogram_zscored.jpg']);
close(fig);

p_smoothed = imgaussfilt(p_zscored, P.spectrogram_sigma);
fig = figure('Color', 'w');
imagesc(t_minutes, f, p_smoothed);
axis xy; colormap('turbo'); cb = colorbar;
ylabel(cb, 'Smoothed Power (Z-score)');
xlabel('Time (minutes)');
ylabel('Frequency (Hz)');
title('2D Gaussian Smoothed Spectrogram');
ylim([0.1 100]); caxis([-1 2]);
saveas(fig, [save_prefix '_spectrogram_smoothed.jpg']);
close(fig);
end


function power = band_power(f, pow_db, range)
% Mean power (dB) between the two frequencies of range, both excluded.
power = mean(pow_db(f > range(1) & f < range(2)));
end


function summarize_condition(mice, name, P, save_prefix)
% Mean spectra before and during the light across mice, and paired t-tests of
% the band power across mice.
n_mice = numel(mice);
pre = zeros(n_mice, numel(mice(1).pow_db_pre));
opto = zeros(n_mice, numel(mice(1).pow_db_opto));
for m = 1:n_mice
    pre(m, :) = smooth(mice(m).pow_db_pre, P.spectrum_smooth);
    opto(m, :) = smooth(mice(m).pow_db_opto, P.spectrum_smooth);
end

fig = figure;
shadedErrorBar(mice(1).f_pre, nanmean(pre, 1), nanstd(pre) / sqrt(n_mice)); hold on;
shadedErrorBar(mice(1).f_opto, nanmean(opto, 1), nanstd(opto) / sqrt(n_mice), 'lineProps', 'm');
xlim([0 80]); ylim([-45 0]);
xlabel('Frequency (Hz)'); ylabel('Power spectral density (dB)');
title(name);
saveas(fig, [save_prefix '_mean_spectrum.jpg']);
close(fig);

for b = 1:numel(P.bands)
    band = P.bands(b);
    band_pre = arrayfun(@(s) band_power(s.f_pre, s.pow_db_pre, band.range), mice);
    band_opto = arrayfun(@(s) band_power(s.f_opto, s.pow_db_opto, band.range), mice);
    [~, p] = ttest(band_pre, band_opto);
    fprintf('%s %s (%g-%g Hz): pre vs light, p = %.4f\n', name, band.name, band.range, p);
end

mid = P.bands(strcmp({P.bands.name}, 'Mid')).range;
mid_pre = arrayfun(@(s) band_power(s.f_pre, s.pow_db_pre, mid), mice);
mid_early = arrayfun(@(s) band_power(s.f_upto5min_opto, s.pow_db_upto5min_opto, mid), mice);
mid_late = arrayfun(@(s) band_power(s.f_after5min_opto, s.pow_db_after5min_opto, mid), mice);
[~, p] = ttest(mid_pre, mid_early);
fprintf('%s Mid: pre vs first %d min of light, p = %.4f\n', name, P.early_light_min, p);
[~, p] = ttest(mid_pre, mid_late);
fprintf('%s Mid: pre vs light after %d min, p = %.4f\n', name, P.early_light_min, p);
end
