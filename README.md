# Multi-Channel EEG Viewer & Analyzer

A desktop multi-channel EEG acquisition and playback studio with bandpass/notch filtering, Welch PSD spectrum analysis, and clinical EEG band-power computation.

## Features

- [x] Real-time serial acquisition (Arduino) and multi-channel CSV file playback
- [x] Configurable bandpass (0.1–70 Hz) and 50 Hz powerline notch filtering
- [x] Multi-channel offset plotting with channel visibility and differential pair comparison
- [x] Live FFT / Welch Power Spectral Density (PSD) analysis
- [x] Automated Delta, Theta, Alpha, Beta, and Gamma band-power computation

## Preview GIF

![Animated Demo](./docs/preview.gif)

## Main Technologies Used

- Python
- PyQT5
- pyqtgraph
- SciPy & NumPy
- PySerial

## Team Members

| Name |
| --- |
| Amr Doma |
