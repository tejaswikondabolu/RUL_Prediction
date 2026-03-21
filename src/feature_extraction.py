import numpy as np
from scipy.stats import skew, kurtosis
from scipy.fft import fft
from scipy.signal import welch

def extract_time_features(signal):
    mean_val = np.mean(signal)
    rms = np.sqrt(np.mean(signal**2))
    std = np.std(signal)
    var = np.var(signal)
    skewness = skew(signal)
    kurt = kurtosis(signal)
    peak_to_peak = np.ptp(signal)
    crest_factor = np.max(np.abs(signal)) / rms
    shape_factor = rms / np.mean(np.abs(signal))
    impulse_factor = np.max(np.abs(signal)) / np.mean(np.abs(signal))

    return [
        mean_val, rms, std, var, skewness,
        kurt, peak_to_peak, crest_factor,
        shape_factor, impulse_factor
    ]

def extract_frequency_features(signal, fs=25600):
    freqs, psd = welch(signal, fs=fs)

    spectral_centroid = np.sum(freqs * psd) / np.sum(psd)
    spectral_entropy = -np.sum(psd * np.log(psd + 1e-12))
    dominant_freq = freqs[np.argmax(psd)]
    band_power = np.sum(psd)
    freq_rms = np.sqrt(np.mean(psd**2))

    return [
        spectral_centroid,
        spectral_entropy,
        dominant_freq,
        band_power,
        freq_rms
    ]

def extract_features(signal):
    time_features = extract_time_features(signal)
    freq_features = extract_frequency_features(signal)
    return np.array(time_features + freq_features)