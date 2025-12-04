"""
Signal processing and analysis functions for EEG Viewer
"""

import numpy as np
from scipy import signal


def butter_bandpass(lowcut, highcut, fs, order=4):
    """Design a Butterworth bandpass filter"""
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    if low <= 0:
        low = 1e-6
    if high >= 1.0:
        high = 0.999999
    b, a = signal.butter(order, [low, high], btype='band')
    return b, a


def apply_bandpass(x, fs, lowcut=0.1, highcut=70.0, order=4):
    """Apply bandpass filter to signal"""
    if x is None or len(x) < 4:
        return x
    b, a = butter_bandpass(lowcut, highcut, fs, order=order)
    try:
        padlen = 3 * max(len(a), len(b))
        if len(x) <= padlen:
            return signal.lfilter(b, a, x)
        return signal.filtfilt(b, a, x)
    except Exception:
        try:
            return signal.lfilter(b, a, x)
        except Exception:
            return x


def apply_notch(x, fs, freq=50.0, Q=30.0):
    """Apply notch filter to signal"""
    if x is None or len(x) < 4:
        return x
    try:
        w0 = freq / (fs / 2.0)
        if w0 <= 0 or w0 >= 1.0:
            return x
        b, a = signal.iirnotch(w0, Q)
        padlen = 3 * max(len(a), len(b))
        if len(x) <= padlen:
            return signal.lfilter(b, a, x)
        return signal.filtfilt(b, a, x)
    except Exception:
        try:
            return signal.lfilter(b, a, x)
        except Exception:
            return x


def apply_filters(x, fs, enable_bandpass=True, enable_notch=True, lowcut=0.1, highcut=70.0, notch_freq=50.0):
    """Apply bandpass and notch filters to signal"""
    y = np.array(x, dtype=float)
    if enable_notch:
        y = apply_notch(y, fs, freq=notch_freq)
    if enable_bandpass:
        y = apply_bandpass(y, fs, lowcut=lowcut, highcut=highcut)
    return y


def compute_welch_psd(x, fs, nperseg=None, noverlap=None):
    """Compute power spectral density using Welch's method"""
    if nperseg is None:
        nperseg = int(fs)
    if nperseg <= 0:
        nperseg = min(len(x), 256)
    if noverlap is None:
        noverlap = int(0.5 * nperseg)
    if len(x) < 2:
        return np.array([]), np.array([])
    f, Pxx = signal.welch(x, fs=fs, nperseg=min(nperseg, len(x)), 
                          noverlap=min(noverlap, max(0, len(x)-1)), scaling='density')
    return f, Pxx


def compute_band_powers(x, fs, bands=None, nperseg=None):
    """Compute power in different frequency bands"""
    if bands is None:
        bands = [
            ("delta", 0.5, 4),
            ("theta", 4, 8),
            ("alpha", 8, 13),
            ("beta", 13, 30),
            ("gamma", 30, 80),
        ]
    f, Pxx = compute_welch_psd(x, fs, nperseg=nperseg)
    bandpowers = {}
    if f.size == 0 or Pxx.size == 0:
        for name, _, _ in bands:
            bandpowers[name] = 0.0
        return bandpowers
    for name, f0, f1 in bands:
        mask = (f >= f0) & (f < f1)
        if mask.any():
            pw = np.trapz(Pxx[mask], f[mask])
        else:
            pw = 0.0
        bandpowers[name] = float(pw)
    return bandpowers
