"""
EEG Viewer Interface - Main Window
"""

import sys
import time
from collections import deque

import numpy as np
import pyqtgraph as pg
import serial.tools.list_ports

from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QPushButton,
    QLabel, QComboBox, QFileDialog, QGroupBox, QFormLayout, QListWidget,
    QListWidgetItem, QCheckBox, QTabWidget, QTableWidget, QTableWidgetItem,
    QAbstractItemView
)

from classes import SerialReaderThread, FilePlayer
from functions import apply_filters, compute_band_powers


class EEGViewer(QMainWindow):
    """Main EEG Viewer Application Window"""
    
    def __init__(self):
        super().__init__()
        self.setWindowTitle("EEG Viewer — Serial or Multi-channel File (with Analysis)")
        self.resize(1300, 800)
        
        # Apply dark theme
        self._apply_dark_theme()

        # Initialize data members
        self.sample_rate = 1000.0  # Fixed 1000Hz
        self.window_seconds = 1  # Fixed 1 second window
        self.buffer_len = int(self.window_seconds * self.sample_rate)
        self.buffers = []
        self.t_buffer = deque()  # No maxlen - keep all data
        self.diff_buffer = deque()  # No maxlen - keep all data
        self._start_time = time.time()
        self.channel_names = []
        self.num_channels = 0
        self._serial_thread = None
        self._file_player = FilePlayer()
        self._is_playing = False  # Track playback state
        self._pause_time_offset = 0.0  # Track time offset when pausing
        
        # Initialize curve lists before UI setup
        self.serial_curves = []
        self.file_curves = []
        self.serial_diff_curve = None
        self.file_diff_curve = None
        self.curves = []
        self.diff_curve = None
        self.plot_widget = None
        
        # Setup UI
        self._setup_ui()
        
        # Connect signals
        self._file_player.sample_emitted.connect(self._on_sample)
        self._file_player.finished.connect(self._on_playback_finished)
        
        # Start plot update timer
        self._plot_timer = QTimer()
        self._plot_timer.setInterval(30)
        self._plot_timer.timeout.connect(self._update_plot)
        self._plot_timer.start()
        
        # Set initial tab to file playback
        self.mode_tabs.setCurrentIndex(1)
    
    def _apply_dark_theme(self):
        """Apply dark theme to the application"""
        dark_stylesheet = """
        QMainWindow, QWidget {
            background-color: #2b2b2b;
            color: #e0e0e0;
        }
        QGroupBox {
            background-color: #353535;
            border: 1px solid #555555;
            border-radius: 5px;
            margin-top: 10px;
            padding-top: 10px;
            font-weight: bold;
        }
        QGroupBox::title {
            subcontrol-origin: margin;
            left: 10px;
            padding: 0 5px;
        }
        QPushButton {
            background-color: #404040;
            border: 1px solid #555555;
            border-radius: 3px;
            padding: 5px 15px;
            color: #e0e0e0;
        }
        QPushButton:hover {
            background-color: #4a4a4a;
            border: 1px solid #666666;
        }
        QPushButton:pressed {
            background-color: #353535;
        }
        QPushButton:disabled {
            background-color: #2b2b2b;
            color: #666666;
        }
        QComboBox {
            background-color: #404040;
            border: 1px solid #555555;
            border-radius: 3px;
            padding: 3px;
            color: #e0e0e0;
        }
        QComboBox:hover {
            border: 1px solid #666666;
        }
        QComboBox::drop-down {
            border: none;
        }
        QComboBox QAbstractItemView {
            background-color: #404040;
            selection-background-color: #4a90d9;
            color: #e0e0e0;
        }
        QListWidget {
            background-color: #353535;
            border: 1px solid #555555;
            border-radius: 3px;
            color: #e0e0e0;
        }
        QListWidget::item:selected {
            background-color: #4a90d9;
        }
        QListWidget::item:hover {
            background-color: #404040;
        }
        QTableWidget {
            background-color: #353535;
            alternate-background-color: #3a3a3a;
            border: 1px solid #555555;
            gridline-color: #555555;
            color: #e0e0e0;
        }
        QTableWidget::item {
            padding: 5px;
        }
        QHeaderView::section {
            background-color: #404040;
            border: 1px solid #555555;
            padding: 5px;
            color: #e0e0e0;
            font-weight: bold;
        }
        QCheckBox {
            color: #e0e0e0;
            spacing: 5px;
        }
        QCheckBox::indicator {
            width: 18px;
            height: 18px;
            border: 1px solid #555555;
            border-radius: 3px;
            background-color: #353535;
        }
        QCheckBox::indicator:checked {
            background-color: #4a90d9;
            border: 1px solid #4a90d9;
        }
        QCheckBox::indicator:hover {
            border: 1px solid #666666;
        }
        QLabel {
            color: #e0e0e0;
        }
        QTabWidget::pane {
            border: 1px solid #555555;
            background-color: #2b2b2b;
        }
        QTabBar::tab {
            background-color: #353535;
            border: 1px solid #555555;
            padding: 8px 16px;
            color: #e0e0e0;
        }
        QTabBar::tab:selected {
            background-color: #4a90d9;
            border-bottom: 2px solid #4a90d9;
        }
        QTabBar::tab:hover {
            background-color: #404040;
        }
        QStatusBar {
            background-color: #353535;
            color: #e0e0e0;
        }
        QScrollBar:vertical {
            background-color: #2b2b2b;
            width: 12px;
            border: none;
        }
        QScrollBar::handle:vertical {
            background-color: #555555;
            border-radius: 6px;
            min-height: 20px;
        }
        QScrollBar::handle:vertical:hover {
            background-color: #666666;
        }
        QScrollBar:horizontal {
            background-color: #2b2b2b;
            height: 12px;
            border: none;
        }
        QScrollBar::handle:horizontal {
            background-color: #555555;
            border-radius: 6px;
            min-width: 20px;
        }
        QScrollBar::handle:horizontal:hover {
            background-color: #666666;
        }
        """
        self.setStyleSheet(dark_stylesheet)
        
        # Configure pyqtgraph colors for dark theme
        pg.setConfigOption('background', '#2b2b2b')
        pg.setConfigOption('foreground', '#e0e0e0')
    
    def _setup_ui(self):
        """Setup the user interface"""
        # Central widget
        w = QWidget()
        self.setCentralWidget(w)
        main_layout = QVBoxLayout(w)

        # Main tab widget for modes
        self.mode_tabs = QTabWidget()
        main_layout.addWidget(self.mode_tabs)
        self.mode_tabs.currentChanged.connect(self._on_mode_tab_change)

        # Setup serial and file mode tabs
        self._setup_serial_tab()
        self._setup_file_tab()
        
        # Status bar
        self.status_bar = self.statusBar()
        self.status_bar.showMessage("Ready")
    
    def _setup_serial_tab(self):
        """Setup serial mode tab"""
        self.serial_mode_widget = QWidget()
        serial_mode_layout = QVBoxLayout(self.serial_mode_widget)
        
        # Serial controls group
        self.serial_group = QGroupBox("Serial (Arduino)")
        sg_layout = QFormLayout()
        self.serial_group.setLayout(sg_layout)
        self.port_combo = QComboBox()
        self.refresh_ports()
        self.baud_combo = QComboBox()
        self.baud_combo.addItems(["9600", "19200", "38400", "57600", "115200"])
        self.connect_btn = QPushButton("Connect")
        self.connect_btn.clicked.connect(self.toggle_serial)
        self.serial_status = QLabel("Disconnected")
        refresh_btn = QPushButton("Refresh ports")
        refresh_btn.clicked.connect(self.refresh_ports)
        sg_layout.addRow("Port:", self.port_combo)
        sg_layout.addRow("Baud:", self.baud_combo)
        btns = QHBoxLayout()
        btns.addWidget(self.connect_btn)
        btns.addWidget(refresh_btn)
        sg_layout.addRow(btns)
        sg_layout.addRow("Status:", self.serial_status)
        serial_mode_layout.addWidget(self.serial_group)
        
        # Serial viewer and analysis tabs
        self.serial_tabs = QTabWidget()
        serial_mode_layout.addWidget(self.serial_tabs)
        
        # Serial viewer tab
        self.serial_viewer_tab = QWidget()
        serial_vlay = QVBoxLayout(self.serial_viewer_tab)
        self.serial_plot_widget = pg.PlotWidget(title="EEG (channels)")
        self.serial_plot_widget.showGrid(x=True, y=True)
        # Enable mouse interactions for panning and zooming
        self.serial_plot_widget.setMouseEnabled(x=True, y=True)
        serial_vlay.addWidget(self.serial_plot_widget)
        self.serial_tabs.addTab(self.serial_viewer_tab, "Viewer")
        
        # Serial analysis tab
        self._setup_analysis_tab(True)
        
        # Add serial mode tab to main tabs
        self.mode_tabs.addTab(self.serial_mode_widget, "Real-time (Serial)")
    
    def _setup_file_tab(self):
        """Setup file playback mode tab"""
        self.file_mode_widget = QWidget()
        file_mode_layout = QVBoxLayout(self.file_mode_widget)
        
        # File controls group
        self.file_group = QGroupBox("File Playback")
        fg_layout = QFormLayout()
        self.file_group.setLayout(fg_layout)
        self.load_btn = QPushButton("Load file")
        self.load_btn.clicked.connect(self.load_file)
        self.file_label = QLabel("<no file>")
        self.play_btn = QPushButton("Play")
        self.play_btn.setEnabled(False)
        self.play_btn.clicked.connect(self.toggle_playback)
        fg_layout.addRow(self.load_btn, self.file_label)
        fg_layout.addRow(self.play_btn)

        # Channel list
        self.select_all_btn = QPushButton("Select All")
        self.select_all_btn.clicked.connect(self._toggle_select_all)
        fg_layout.addRow(QLabel("Channels (show/hide):"), self.select_all_btn)
        self.channel_list = QListWidget()
        self.channel_list.itemChanged.connect(self._on_channel_toggled)
        self.channel_list.setMaximumWidth(220)
        fg_layout.addRow("", self.channel_list)

        # Difference controls
        self.diff_combo_a = QComboBox()
        self.diff_combo_b = QComboBox()
        self.diff_checkbox = QCheckBox("Show channel difference (A - B)")
        self.diff_checkbox.stateChanged.connect(self._on_diff_toggled)
        fg_layout.addRow(QLabel("Channel A:"), self.diff_combo_a)
        fg_layout.addRow(QLabel("Channel B:"), self.diff_combo_b)
        fg_layout.addRow(self.diff_checkbox)

        # Filter controls
        self.filter_group = QGroupBox("Filters (applied to display & analysis)")
        fg2 = QFormLayout()
        self.filter_group.setLayout(fg2)
        self.bp_checkbox = QCheckBox("Enable bandpass (0.1 - 70 Hz)")
        self.bp_checkbox.setChecked(True)
        self.notch_checkbox = QCheckBox("Enable notch (50 Hz)")
        self.notch_checkbox.setChecked(True)
        fg2.addRow(self.bp_checkbox)
        fg2.addRow(self.notch_checkbox)
        fg_layout.addRow(self.filter_group)

        # Offset checkbox
        self.offset_checkbox = QCheckBox("Vertical offset channels")
        self.offset_checkbox.setChecked(True)
        self.offset_checkbox.stateChanged.connect(self._update_plot)
        fg_layout.addRow(self.offset_checkbox)

        file_mode_layout.addWidget(self.file_group)
        
        # File viewer and analysis tabs
        self.file_tabs = QTabWidget()
        file_mode_layout.addWidget(self.file_tabs)
        
        # File viewer tab
        self.file_viewer_tab = QWidget()
        file_vlay = QVBoxLayout(self.file_viewer_tab)
        self.file_plot_widget = pg.PlotWidget(title="EEG (channels)")
        self.file_plot_widget.showGrid(x=True, y=True)
        # Enable mouse interactions for panning and zooming
        self.file_plot_widget.setMouseEnabled(x=True, y=True)
        file_vlay.addWidget(self.file_plot_widget)
        self.file_tabs.addTab(self.file_viewer_tab, "Viewer")
        
        # File analysis tab
        self._setup_analysis_tab(False)
        
        # Add file mode tab to main tabs
        self.mode_tabs.addTab(self.file_mode_widget, "File Playback")
        
        # Set default active references to file mode
        self.curves = self.file_curves
        self.diff_curve = self.file_diff_curve
        self.plot_widget = self.file_plot_widget
    
    def _setup_analysis_tab(self, is_serial):
        """Setup analysis tab for serial or file mode"""
        if is_serial:
            analysis_tab = QWidget()
            analysis_layout = QHBoxLayout(analysis_tab)
            prefix = "serial"
            parent_tabs = self.serial_tabs
        else:
            analysis_tab = QWidget()
            analysis_layout = QHBoxLayout(analysis_tab)
            prefix = "file"
            parent_tabs = self.file_tabs
        
        # Left: controls
        left = QVBoxLayout()
        analysis_layout.addLayout(left, 1)
        left.addWidget(QLabel("Select channel for FFT & Band Powers"))
        
        psd_combo = QComboBox()
        setattr(self, f"{prefix}_psd_channel_combo", psd_combo)
        left.addWidget(psd_combo)

        compute_btn = QPushButton("Compute FFT & Band Powers")
        compute_btn.clicked.connect(lambda: self._compute_analysis(is_serial=is_serial))
        setattr(self, f"{prefix}_compute_btn", compute_btn)
        left.addWidget(compute_btn)

        left.addWidget(QLabel("Bandpower Summary"))
        band_table = QTableWidget()
        setattr(self, f"{prefix}_band_table", band_table)
        left.addWidget(band_table)

        # Right: FFT and band plots
        right = QVBoxLayout()
        analysis_layout.addLayout(right, 2)
        
        spec_plot = pg.PlotWidget(title="FFT (1 second = 1000 points @ 1000Hz)")
        spec_plot.setLabel('bottom', 'Frequency (Hz)')
        spec_plot.setLabel('left', 'Power')
        spec_plot.setXRange(0, 80, padding=0.02)  # Fixed range 0-80 Hz
        setattr(self, f"{prefix}_spec_plot", spec_plot)
        right.addWidget(spec_plot)

        fft_curve = spec_plot.plot([], [], pen=pg.mkPen('y', width=2))
        setattr(self, f"{prefix}_fft_curve", fft_curve)

        band_bar_plot = pg.PlotWidget(title="Band Powers")
        setattr(self, f"{prefix}_band_bar_plot", band_bar_plot)
        right.addWidget(band_bar_plot)

        parent_tabs.addTab(analysis_tab, "Analysis")
    
    # ------- Serial Methods --------
    def refresh_ports(self):
        """Refresh list of available serial ports"""
        self.port_combo.clear()
        ports = serial.tools.list_ports.comports()
        if not ports:
            self.port_combo.addItem("No ports")
        else:
            for p in ports:
                self.port_combo.addItem(f"{p.device} — {p.description}", p.device)

    def toggle_serial(self):
        """Toggle serial connection"""
        if self._serial_thread and self._serial_thread.isRunning():
            self._stop_serial()
        else:
            self._start_serial()

    def _start_serial(self):
        """Start serial connection"""
        port_data = self.port_combo.currentData()
        if port_data is None:
            port = self.port_combo.currentText()
        else:
            port = port_data
        baud = int(self.baud_combo.currentText())
        self._serial_thread = SerialReaderThread(port, baud)
        self._serial_thread.sample_received.connect(self._on_sample)
        self._serial_thread.error.connect(self._on_serial_error)
        self._serial_thread.start()
        self.connect_btn.setText("Disconnect")
        self.serial_status.setText(f"Connected {port} @ {baud}")
        self.status_bar.showMessage("Serial connected")

    def _stop_serial(self):
        """Stop serial connection"""
        if self._serial_thread:
            try:
                self._serial_thread.stop()
            except Exception:
                pass
            self._serial_thread = None
        self.connect_btn.setText("Connect")
        self.serial_status.setText("Disconnected")
        self.status_bar.showMessage("Serial disconnected")

    def _on_serial_error(self, msg):
        """Handle serial error"""
        self.status_bar.showMessage(msg)
        self._stop_serial()
    
    # ------- File Methods --------
    def load_file(self):
        """Load EEG data file"""
        path, _ = QFileDialog.getOpenFileName(self, "Open EEG file", "", "CSV/TSV/All Files (*.*)")
        if not path:
            return
        try:
            sr = 1000.0  # Fixed 1000Hz
            n_ch, n_samp, timestamps, ch_names = self._file_player.load_file(path, sr)
            self.file_label.setText(path.split('/')[-1])
            self.play_btn.setEnabled(n_samp > 0)
            self.status_bar.showMessage(f"Loaded file ({n_ch} channels, {n_samp} samples)")

            # Reset buffers and curves
            self.num_channels = n_ch
            self.channel_names = ch_names if ch_names is not None else [f"Ch {i+1}" for i in range(n_ch)]
            self._reset_buffers()
            self._setup_channel_list()
            self._ensure_curves(n_ch)

            # Store timestamps
            self.file_timestamps = timestamps

            # Set sample rate
            self._file_player.set_sample_rate(sr)

            # Populate diff combos
            self.diff_combo_a.clear()
            self.diff_combo_b.clear()
            for name in self.channel_names:
                self.diff_combo_a.addItem(name)
                self.diff_combo_b.addItem(name)
            if self.num_channels >= 2:
                self.diff_combo_a.setCurrentIndex(0)
                self.diff_combo_b.setCurrentIndex(1)

            # Populate analysis channels for both modes
            self.serial_psd_channel_combo.clear()
            self.file_psd_channel_combo.clear()
            for name in self.channel_names:
                self.serial_psd_channel_combo.addItem(name)
                self.file_psd_channel_combo.addItem(name)

        except Exception as e:
            self.status_bar.showMessage(f"Failed to load file: {e}")

    def toggle_playback(self):
        """Toggle file playback"""
        if self._file_player.is_playing():
            # Pause
            self._file_player.stop()
            self._is_playing = False
            # Store current time offset for smooth resume
            if len(self.t_buffer) > 0:
                self._pause_time_offset = np.array(self.t_buffer)[-1]
            self.play_btn.setText("Play")
            self.status_bar.showMessage("Playback paused")
        else:
            # Check if this is a replay (after file finished)
            if self.play_btn.text() == "Replay":
                # Reset player to beginning
                self._file_player._idx = 0
                # Reset buffers and timing
                self._reset_buffers()
                self._pause_time_offset = 0.0
            
            # Resume/Start playback - reset start time to account for pause duration
            self._start_time = time.time() - self._pause_time_offset
            self._file_player.start()
            self._is_playing = True
            self.play_btn.setText("Pause")
            self.status_bar.showMessage("Playing file")
    
    def _on_playback_finished(self):
        """Handle playback finished"""
        self._is_playing = False
        self.play_btn.setText("Replay")
        self.status_bar.showMessage("File finished - Click Replay to start over")
    
    # ------- Buffer and Curve Management --------
    def _reset_buffers(self):
        """Reset data buffers"""
        self.buffer_len = int(self.window_seconds * max(1.0, self.sample_rate))
        self.buffers = [deque() for _ in range(self.num_channels)]  # No maxlen - keep all data
        self.t_buffer = deque()  # No maxlen - keep all data
        self.diff_buffer = deque()  # No maxlen - keep all data
        self._start_time = time.time()

    def _ensure_curves(self, n_ch):
        """Ensure correct number of plot curves exist"""
        for curves_list, plot_widget in [(self.serial_curves, self.serial_plot_widget), 
                                          (self.file_curves, self.file_plot_widget)]:
            while len(curves_list) > n_ch:
                c = curves_list.pop()
                plot_widget.removeItem(c)
            for i in range(len(curves_list), n_ch):
                pen = pg.mkPen(pg.intColor(i, hues=n_ch), width=1)
                c = plot_widget.plot([], [], pen=pen)
                curves_list.append(c)
        
        if self.serial_diff_curve is None:
            self.serial_diff_curve = self.serial_plot_widget.plot([], [], pen=pg.mkPen('w', width=2))
        if self.file_diff_curve is None:
            self.file_diff_curve = self.file_plot_widget.plot([], [], pen=pg.mkPen('w', width=2))
        
        # Update active references
        if self.mode_tabs.currentIndex() == 0:
            self.curves = self.serial_curves
            self.diff_curve = self.serial_diff_curve
            self.plot_widget = self.serial_plot_widget
        else:
            self.curves = self.file_curves
            self.diff_curve = self.file_diff_curve
            self.plot_widget = self.file_plot_widget

    def _setup_channel_list(self):
        """Setup channel visibility list"""
        self.channel_list.blockSignals(True)
        self.channel_list.clear()
        for i, name in enumerate(self.channel_names):
            item = QListWidgetItem(name)
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Checked)
            item.setData(Qt.UserRole, i)
            self.channel_list.addItem(item)
        self.channel_list.blockSignals(False)

    def _toggle_select_all(self):
        """Toggle select/deselect all channels"""
        if self.channel_list.count() == 0:
            return
        all_checked = all(self.channel_list.item(i).checkState() == Qt.Checked 
                         for i in range(self.channel_list.count()))
        new_state = Qt.Unchecked if all_checked else Qt.Checked
        self.channel_list.blockSignals(True)
        for i in range(self.channel_list.count()):
            self.channel_list.item(i).setCheckState(new_state)
        self.channel_list.blockSignals(False)
        self.select_all_btn.setText("Deselect All" if new_state == Qt.Checked else "Select All")
        self._update_plot()
    
    # ------- Event Handlers --------
    def _on_mode_tab_change(self, index):
        """Handle mode tab change"""
        is_serial = index == 0
        if is_serial:
            self.plot_widget = self.serial_plot_widget
            self.curves = self.serial_curves
            self.diff_curve = self.serial_diff_curve
            if self._file_player.is_playing():
                self._file_player.stop()
                self._is_playing = False
                self.play_btn.setText("Play")
        else:
            self.plot_widget = self.file_plot_widget
            self.curves = self.file_curves
            self.diff_curve = self.file_diff_curve
            self._stop_serial()

    def _on_sample(self, value):
        """Handle incoming sample data"""
        # Calculate time - start_time is adjusted on resume to account for pauses
        now = time.time() - self._start_time
        if isinstance(value, (list, tuple, np.ndarray)):
            arr = np.asarray(value, dtype=float)
            if len(self.buffers) != arr.shape[0]:
                self.num_channels = arr.shape[0]
                self.channel_names = [f"Ch {i+1}" for i in range(self.num_channels)]
                self._reset_buffers()
                self._ensure_curves(self.num_channels)
                self._setup_channel_list()
            for ch in range(self.num_channels):
                self.buffers[ch].append(float(arr[ch]))
            self.t_buffer.append(now)
            if self.diff_checkbox.isChecked() and self.diff_combo_a.count() > 0 and self.diff_combo_b.count() > 0:
                idx_a = int(self.diff_combo_a.currentIndex())
                idx_b = int(self.diff_combo_b.currentIndex())
                if 0 <= idx_a < self.num_channels and 0 <= idx_b < self.num_channels:
                    diff_val = float(arr[idx_a]) - float(arr[idx_b])
                    self.diff_buffer.append(diff_val)
                else:
                    self.diff_buffer.append(0.0)
            else:
                if len(self.diff_buffer) < len(self.t_buffer):
                    self.diff_buffer.append(0.0)
        else:
            v = float(value)
            if len(self.buffers) == 0:
                self.num_channels = 1
                self.channel_names = ["Ch 1"]
                self._reset_buffers()
                self._ensure_curves(1)
                self._setup_channel_list()
            self.buffers[0].append(v)
            self.t_buffer.append(now)
            if len(self.diff_buffer) < len(self.t_buffer):
                self.diff_buffer.append(0.0)

    def _on_channel_toggled(self, item: QListWidgetItem):
        """Handle channel visibility toggle"""
        idx = int(item.data(Qt.UserRole))
        visible = (item.checkState() == Qt.Checked)
        if 0 <= idx < len(self.curves):
            self.curves[idx].setVisible(visible)

    def _on_diff_toggled(self, state):
        """Handle difference trace toggle"""
        if self.diff_curve is None:
            return
        self.diff_curve.setVisible(self.diff_checkbox.isChecked())
    
    # ------- Plotting --------
    def _update_plot(self):
        """Update plot with current data"""
        if len(self.t_buffer) == 0 or len(self.buffers) == 0:
            if self.diff_curve is not None:
                self.diff_curve.setData([], [])
            return
        
        offset_enabled = self.offset_checkbox.isChecked()
        stacked = []
        
        # Process each channel - plot all data
        for i in range(self.num_channels):
            ys = np.array(self.buffers[i]) if len(self.buffers[i]) > 0 else np.array([])
            xs_ch = np.array(list(self.t_buffer))[-len(ys):] if len(ys) > 0 else np.array([])
            if ys.size > 0:
                ys_filtered = apply_filters(ys, self.sample_rate, 
                                           enable_bandpass=self.bp_checkbox.isChecked(), 
                                           enable_notch=self.notch_checkbox.isChecked())
            else:
                ys_filtered = ys
            if xs_ch.size == 0:
                if i < len(self.curves):
                    self.curves[i].setData([], [])
                continue
            # Plot all data - no windowing
            xs_plot = xs_ch
            ys_plot = ys_filtered
            if xs_plot.size == 0:
                if i < len(self.curves):
                    self.curves[i].setData([], [])
                continue
            stacked.append((i, xs_plot, ys_plot))

        if not stacked:
            return

        # Calculate spacing for offset
        if offset_enabled:
            ptps = [np.nanmax(y) - np.nanmin(y) if y.size>0 else 1.0 for (_,_,y) in stacked]
            median_ptp = float(np.nanmedian(ptps)) if len(ptps)>0 else 1.0
            spacing = median_ptp * 2.5 if median_ptp > 0 else 1.0
        else:
            spacing = 0.0

        # Plot each channel
        for (i, xs_plot, ys_plot) in stacked:
            if offset_enabled:
                y_plot = ys_plot + (self.num_channels - 1 - i) * spacing
            else:
                y_plot = ys_plot
            if i < len(self.curves):
                self.curves[i].setData(xs_plot, y_plot)
                self.curves[i].setVisible(self._is_channel_checked(i))

        # Plot difference trace
        if self.diff_curve is not None:
            diff_arr = np.array(self.diff_buffer)
            if diff_arr.size > 0:
                # Apply filters to difference trace
                if diff_arr.size > 4:
                    diff_filtered = apply_filters(diff_arr, self.sample_rate, 
                                                  enable_bandpass=self.bp_checkbox.isChecked(), 
                                                  enable_notch=self.notch_checkbox.isChecked())
                else:
                    diff_filtered = diff_arr
                    
                xs_diff = np.array(list(self.t_buffer))[-len(diff_filtered):]
                # Plot all data - no windowing
                xs_plot = xs_diff
                ys_plot = diff_filtered
                if xs_plot.size > 0 and self.diff_checkbox.isChecked():
                    self.diff_curve.setData(xs_plot, ys_plot)
                    self.diff_curve.setVisible(True)
                else:
                    self.diff_curve.setData([], [])
                    self.diff_curve.setVisible(False)
            else:
                self.diff_curve.setData([], [])
                self.diff_curve.setVisible(False)

        # Set axis ranges
        # Only auto-range when playing, allow free control when paused
        if self._is_playing or self._serial_thread is not None:
            # Auto-scroll to show most recent data
            xs = np.array(self.t_buffer)
            if xs.size > 0:
                tmax = xs[-1]
                tmin = max(0, tmax - self.window_seconds)  # Show last 1 second
                self.plot_widget.setXRange(tmin, tmax, padding=0.02)
            
            # Y-axis: fixed range based on mode
            if offset_enabled and self.num_channels > 0:
                # Calculate fixed range based on spacing and number of channels
                # Use a typical signal amplitude of ±1 for each channel
                total_height = (self.num_channels - 1) * spacing + 2.0  # spacing between channels + signal range
                y_center = (self.num_channels - 1) * spacing / 2.0
                margin = total_height * 0.15  # 15% margin
                ymin = -1.0 - margin
                ymax = y_center + (total_height / 2.0) + margin
                self.plot_widget.setYRange(ymin, ymax, padding=0)
            else:
                # No offset: fixed -1 to 1
                self.plot_widget.setYRange(-1, 1, padding=0)

    def _is_channel_checked(self, idx: int) -> bool:
        """Check if channel is visible"""
        if idx < 0 or idx >= self.channel_list.count():
            return True
        item = self.channel_list.item(idx)
        return item.checkState() == Qt.Checked
    
    # ------- Analysis --------
    def _compute_analysis(self, is_serial=False):
        """Compute FFT and band powers"""
        # Select appropriate widgets
        if is_serial:
            psd_combo = self.serial_psd_channel_combo
            band_table = self.serial_band_table
            spec_plot = self.serial_spec_plot
            fft_curve = self.serial_fft_curve
            band_bar_plot = self.serial_band_bar_plot
        else:
            psd_combo = self.file_psd_channel_combo
            band_table = self.file_band_table
            spec_plot = self.file_spec_plot
            fft_curve = self.file_fft_curve
            band_bar_plot = self.file_band_bar_plot
            
        ch_idx = psd_combo.currentIndex()
        if ch_idx < 0 or ch_idx >= self.num_channels:
            self.status_bar.showMessage("Select a valid channel for analysis")
            return
        
        # Fixed: 1 second = 1000 points @ 1000Hz
        nperseg = 1000
        bands = [("delta", 0.5, 4), ("theta", 4, 8), ("alpha", 8, 13), 
                 ("beta", 13, 30), ("gamma", 30, 80)]

        # Prepare band table - single channel only
        band_table.clear()
        band_table.setColumnCount(len(bands) + 1)
        headers = ["Channel"] + [b[0] for b in bands]
        band_table.setHorizontalHeaderLabels(headers)
        band_table.setRowCount(1)

        # Compute band powers for selected channel
        ch_buf = np.array(self.buffers[ch_idx]) if len(self.buffers[ch_idx]) > 0 else np.array([])
        if ch_buf.size == 0:
            vals = [0.0] * len(bands)
        else:
            n_needed = min(len(ch_buf), 1000)
            x = ch_buf[-n_needed:]
            xf = apply_filters(x, self.sample_rate, 
                             enable_bandpass=self.bp_checkbox.isChecked(), 
                             enable_notch=self.notch_checkbox.isChecked())
            bandpowers = compute_band_powers(xf, self.sample_rate, bands=bands, 
                                            nperseg=min(len(xf), nperseg))
            vals = [bandpowers[b[0]] for b in bands]
        
        # Fill table
        band_table.setItem(0, 0, QTableWidgetItem(self.channel_names[ch_idx]))
        for c, v in enumerate(vals, start=1):
            item = QTableWidgetItem(f"{v:.5g}")
            item.setTextAlignment(Qt.AlignCenter)
            band_table.setItem(0, c, item)

        band_table.resizeColumnsToContents()
        band_table.resizeRowsToContents()

        # Compute FFT for primary channel
        ch_buf_full = np.array(self.buffers[ch_idx]) if len(self.buffers[ch_idx]) > 0 else np.array([])
        if ch_buf_full.size > 0:
            n_points = min(len(ch_buf_full), 1000)
            data_segment = ch_buf_full[-n_points:]
            data_segment = apply_filters(data_segment, self.sample_rate, 
                                        enable_bandpass=self.bp_checkbox.isChecked(), 
                                        enable_notch=self.notch_checkbox.isChecked())

            if len(data_segment) >= 4:
                sp = np.fft.rfft(data_segment)
                power = np.abs(sp) ** 2
                freqs = np.fft.rfftfreq(len(data_segment), d=1.0 / self.sample_rate)
                
                # Filter to 0-80 Hz range
                mask = freqs <= 80
                freqs = freqs[mask]
                power = power[mask]
                
                fft_curve.setData(freqs, power)
                spec_plot.setXRange(0, 80, padding=0.02)  # Fixed range 0-80 Hz
                if power.size > 0:
                    spec_plot.setYRange(0, np.max(power) * 1.1, padding=0.02)
            else:
                fft_curve.setData([], [])
        else:
            fft_curve.setData([], [])

        # Update band bar plot
        band_bar_plot.clear()
        names = [b[0] for b in bands]
        x = np.arange(len(names))
        bg = pg.BarGraphItem(x=x, height=vals, width=0.6, brush='r')
        band_bar_plot.addItem(bg)
        band_bar_plot.getAxis('bottom').setTicks([list(zip(x, names))])
        band_bar_plot.setLabel('left', 'Power')
    
    # ------- Cleanup --------
    def closeEvent(self, event):
        """Handle window close"""
        if self._serial_thread and self._serial_thread.isRunning():
            try:
                self._serial_thread.stop()
            except Exception:
                pass
        if self._file_player.is_playing():
            self._file_player.stop()
        event.accept()
