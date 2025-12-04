"""
EEG Viewer Application - Main Entry Point

A multi-channel EEG viewer supporting:
- Real-time data acquisition from serial (Arduino)
- Multi-channel file playback from CSV files
- Signal filtering (bandpass, notch)
- FFT analysis and band power computation
- Channel visualization with vertical offset

Dependencies:
    pip install pyqt5 pyqtgraph pyserial numpy pandas scipy

Usage:
    python main.py
"""

import sys
from PyQt5.QtWidgets import QApplication
from interface import EEGViewer


def main():
    """Main application entry point"""
    app = QApplication(sys.argv)
    app.setApplicationName("EEG Viewer")
    
    # Create and show main window
    window = EEGViewer()
    window.show()
    
    # Start event loop
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
