import numpy as np
from scipy.stats import skew, kurtosis
from scipy.fft import fft
from scipy.signal import welch
import pywt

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

def extract_wavelet_features(signal, wavelet='db4', level=3):
    coeffs = pywt.wavedec(signal, wavelet, level=level)
    
    features = []
    for i, c in enumerate(coeffs):
        features.extend([
            np.mean(c),
            np.std(c),
            np.sqrt(np.mean(c**2)),
            np.max(np.abs(c)),
            skew(c) if len(c) > 2 else 0,
            kurtosis(c) if len(c) > 2 else 0,
            np.sum(c**2),
        ])
    return features

def extract_features(signal):
    time_features = extract_time_features(signal)
    freq_features = extract_frequency_features(signal)
    return np.array(time_features + freq_features)

def extract_all_features(signal):
    time_features = extract_time_features(signal)
    freq_features = extract_frequency_features(signal)
    wavelet_features = extract_wavelet_features(signal)
    return np.array(time_features + freq_features + wavelet_features)