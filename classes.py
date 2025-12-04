"""
Helper classes for EEG Viewer
"""

import numpy as np
import pandas as pd
import serial
from PyQt5.QtCore import QThread, pyqtSignal, QTimer, QObject


class SerialReaderThread(QThread):
    """Thread for reading data from serial port (Arduino)"""
    sample_received = pyqtSignal(float)
    error = pyqtSignal(str)

    def __init__(self, port: str, baud: int = 115200, parent=None):
        super().__init__(parent)
        self.port = port
        self.baud = baud
        self._running = False
        self._ser = None

    def run(self):
        try:
            self._ser = serial.Serial(self.port, self.baud, timeout=1)
        except Exception as e:
            self.error.emit(f"Cannot open serial port: {e}")
            return

        self._running = True
        # Read loop
        while self._running:
            try:
                line = self._ser.readline()
                if not line:
                    continue
                try:
                    s = line.decode(errors='ignore').strip()
                except Exception:
                    s = str(line)
                # try to find a float in the line
                val = self._parse_value_from_line(s)
                if val is not None:
                    self.sample_received.emit(val)
            except Exception as e:
                self.error.emit(f"Serial read error: {e}")
                break

        # cleanup
        try:
            if self._ser and self._ser.is_open:
                self._ser.close()
        except Exception:
            pass

    def stop(self):
        self._running = False
        self.wait(1000)

    @staticmethod
    def _parse_value_from_line(s: str):
        """Extract numeric value from serial line"""
        # handle comma/space separated values; pick first numeric token.
        for token in s.replace(',', ' ').split():
            try:
                return float(token)
            except ValueError:
                # try to strip non-numeric chars
                stripped = ''.join(ch for ch in token if (ch.isdigit() or ch in '.-+eE'))
                try:
                    return float(stripped)
                except Exception:
                    continue
        return None


class FilePlayer(QObject):
    """Player for multi-channel EEG data from CSV files"""
    sample_emitted = pyqtSignal(object)
    finished = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._data = None
        self._idx = 0
        self._timer = QTimer()
        self._timer.timeout.connect(self._emit_step)
        self._interval_ms = 20
        self.playing = False

    def load_file(self, path: str, sample_rate: float):
        """Load EEG data from CSV file"""
        timestamps = None
        channel_names = None
        df = None
        try:
            df_try = pd.read_csv(path, header=0)
            col_names = list(df_try.columns)
            col_nums = []
            convertible = True
            for c in col_names:
                try:
                    col_nums.append(float(c))
                except Exception:
                    convertible = False
                    break
            if convertible and df_try.shape[0] > 0:
                df = df_try
                timestamps = np.array(col_nums, dtype=float)
            else:
                df = pd.read_csv(path, header=None)
        except Exception:
            df = pd.read_csv(path, header=None)

        if df.shape[1] == 0:
            raise ValueError("No data found in file")

        first_col_numeric = pd.to_numeric(df.iloc[:, 0], errors='coerce').notnull().all()
        if not first_col_numeric:
            channel_names = df.iloc[:, 0].astype(str).tolist()
            data_df = df.iloc[:, 1:]
        else:
            data_df = df

        data_df = data_df.apply(pd.to_numeric, errors='coerce')
        data = data_df.values.astype(float)
        num_channels, num_samples = data.shape

        if timestamps is None:
            if sample_rate <= 0:
                sample_rate = 1.0
            timestamps = np.arange(num_samples) / float(sample_rate)

        self._data = data
        self._idx = 0
        return num_channels, num_samples, timestamps, channel_names

    def set_sample_rate(self, hz: float):
        """Set playback sample rate"""
        if hz <= 0:
            hz = 1
        self._interval_ms = int(1000.0 / hz)
        if self._timer.isActive():
            self._timer.setInterval(self._interval_ms)

    def start(self):
        """Start playback"""
        if self._data is None or self._data.size == 0:
            return
        self.playing = True
        self._timer.start(self._interval_ms)

    def stop(self):
        """Stop playback"""
        self.playing = False
        self._timer.stop()

    def _emit_step(self):
        """Emit one sample (column) from data"""
        if self._data is None:
            self.stop()
            self.finished.emit()
            return
        num_channels, num_samples = self._data.shape
        if self._idx >= num_samples:
            self.stop()
            self.finished.emit()
            return
        col = self._data[:, self._idx]
        self.sample_emitted.emit(col)
        self._idx += 1

    def is_playing(self):
        """Check if currently playing"""
        return self.playing
