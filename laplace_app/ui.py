from PyQt5.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QLineEdit, QPushButton, QComboBox, QTabWidget,
    QScrollArea, QMessageBox, QSplitter, QFrame,
)
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtGui import QFont

from laplace_app.transform_engine import (
    parse_expression, forward_laplace, inverse_laplace,
    evaluate_time_domain, evaluate_frequency_response,
    auto_time_range, sanitize_latex, compute_with_timeout,
    TransformResult,
)
from laplace_app.plot_widgets import (
    TimeDomainPlot, SDomainPlot, LaTeXDisplayWidget,
)


FORWARD_PRESETS = [
    ("-- Select a preset waveform --", ""),
    ("Pure sine: sin(3t)", "sin(3*t)"),
    ("Damped cosine: e^(-2t)cos(t)", "exp(-2*t)*cos(t)"),
    ("Damped sine: e^(-t)sin(5t)", "exp(-t)*sin(5*t)"),
    ("Unit step: u(t)", "Heaviside(t)"),
    ("Rectangular pulse: u(t) - u(t-2)", "Heaviside(t) - Heaviside(t-2)"),
    ("Ramp: t*u(t)", "t * Heaviside(t)"),
    ("Polynomial-exponential: t^2 * e^(-t)", "t**2 * exp(-t)"),
    ("Impulse: delta(t)", "DiracDelta(t)"),
    ("Delayed ramp: (t-1)*u(t-1)", "(t-1) * Heaviside(t-1)"),
    ("Sawtooth-like: t - t*u(t-1) + (t-2)*u(t-2)", "t*Heaviside(t) - t*Heaviside(t-1) + (t-2)*Heaviside(t-2)"),
    ("Decaying oscillation: e^(-0.5t)sin(2t)", "exp(-0.5*t)*sin(2*t)"),
]

INVERSE_PRESETS = [
    ("-- Select a preset F(s) --", ""),
    ("1/(s^2 + 4)  [sine]", "1/(s**2 + 4)"),
    ("s/(s^2 + 4)  [cosine]", "s/(s**2 + 4)"),
    ("1/(s+1)  [exponential decay]", "1/(s+1)"),
    ("s/((s+1)*(s+2))  [partial fractions]", "s/((s+1)*(s+2))"),
    ("1/(s+1)^3  [repeated poles]", "1/(s+1)**3"),
    ("(s+1)/(s^2+2s+5)  [damped sine/cosine]", "(s+1)/(s**2+2*s+5)"),
    ("1/s^2  [ramp]", "1/s**2"),
    ("1/s  [step]", "1/s"),
    ("(1 - e^(-2s))/s  [rectangular pulse]", "(1 - exp(-2*s))/s"),
    ("s/(s^2+1)^2  [modulated sine]", "s/(s**2+1)**2"),
]

DARK_STYLE = """
QMainWindow, QWidget {
    background-color: #1e1e1e;
    color: #e0e0e0;
}
QTabWidget::pane {
    border: 1px solid #444;
    background-color: #1e1e1e;
}
QTabBar::tab {
    background-color: #2b2b2b;
    color: #cccccc;
    padding: 8px 20px;
    margin-right: 2px;
    border: 1px solid #444;
    border-bottom: none;
    border-top-left-radius: 4px;
    border-top-right-radius: 4px;
    font-size: 13px;
}
QTabBar::tab:selected {
    background-color: #3a3a3a;
    color: #ffffff;
    border-bottom: 2px solid #00bfff;
}
QLineEdit {
    background-color: #2b2b2b;
    color: #e0e0e0;
    border: 1px solid #555;
    border-radius: 4px;
    padding: 8px 12px;
    font-size: 14px;
    font-family: "Consolas", "Fira Code", monospace;
}
QLineEdit:focus {
    border: 1px solid #00bfff;
}
QPushButton {
    background-color: #00bfff;
    color: #1e1e1e;
    border: none;
    border-radius: 4px;
    padding: 8px 24px;
    font-size: 13px;
    font-weight: bold;
}
QPushButton:hover {
    background-color: #33ccff;
}
QPushButton:pressed {
    background-color: #0099cc;
}
QComboBox {
    background-color: #2b2b2b;
    color: #cccccc;
    border: 1px solid #555;
    border-radius: 4px;
    padding: 6px 12px;
    font-size: 12px;
}
QComboBox QAbstractItemView {
    background-color: #2b2b2b;
    color: #cccccc;
    selection-background-color: #3a3a3a;
}
QLabel {
    color: #cccccc;
}
QScrollArea {
    border: none;
}
"""


class ComputeWorker(QThread):
    finished = pyqtSignal(object)
    error = pyqtSignal(str)

    def __init__(self, func, args, timeout=15):
        super().__init__()
        self._func = func
        self._args = args
        self._timeout = timeout

    def run(self):
        try:
            result = compute_with_timeout(self._func, self._args, self._timeout)
            self.finished.emit(result)
        except Exception as e:
            self.error.emit(str(e))


class TransformTab(QWidget):
    def __init__(self, direction='forward', parent=None):
        super().__init__(parent)
        self.direction = direction
        self._worker = None
        self._setup_ui()

    def _setup_ui(self):
        main_layout = QVBoxLayout(self)
        main_layout.setSpacing(8)
        main_layout.setContentsMargins(12, 12, 12, 12)

        # Scroll area for all content
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll_content = QWidget()
        layout = QVBoxLayout(scroll_content)
        layout.setSpacing(10)

        # --- Input section ---
        input_frame = QFrame()
        input_frame.setStyleSheet("QFrame { background-color: #252525; border-radius: 6px; padding: 8px; }")
        input_layout = QVBoxLayout(input_frame)

        if self.direction == 'forward':
            title = "Forward Laplace Transform:  f(t)  -->  F(s)"
            input_label = "Enter f(t):"
            placeholder = "e.g. sin(3*t) + exp(-2*t)*cos(t)"
        else:
            title = "Inverse Laplace Transform:  F(s)  -->  f(t)"
            input_label = "Enter F(s):"
            placeholder = "e.g. 1/(s^2 + 4)"

        header = QLabel(title)
        header.setFont(QFont("Segoe UI", 14, QFont.Weight.Bold))
        header.setStyleSheet("color: #00bfff; padding: 4px 0;")
        input_layout.addWidget(header)

        # Input row
        row = QHBoxLayout()
        lbl = QLabel(input_label)
        lbl.setFont(QFont("Segoe UI", 12))
        self.input_field = QLineEdit()
        self.input_field.setPlaceholderText(placeholder)
        self.input_field.setMinimumWidth(400)
        self.compute_btn = QPushButton("Compute")
        self.compute_btn.setMinimumWidth(100)

        row.addWidget(lbl)
        row.addWidget(self.input_field, stretch=1)
        row.addWidget(self.compute_btn)
        input_layout.addLayout(row)

        # Preset combo
        preset_row = QHBoxLayout()
        preset_label = QLabel("Presets:")
        preset_label.setFont(QFont("Segoe UI", 11))
        self.preset_combo = QComboBox()
        presets = FORWARD_PRESETS if self.direction == 'forward' else INVERSE_PRESETS
        for name, expr in presets:
            self.preset_combo.addItem(name, expr)
        self.preset_combo.setMinimumWidth(350)

        preset_row.addWidget(preset_label)
        preset_row.addWidget(self.preset_combo, stretch=1)
        input_layout.addLayout(preset_row)

        layout.addWidget(input_frame)

        # --- Status label ---
        self.status_label = QLabel("")
        self.status_label.setWordWrap(True)
        self.status_label.setFont(QFont("Segoe UI", 11))
        self.status_label.setMinimumHeight(20)
        layout.addWidget(self.status_label)

        # --- LaTeX display section ---
        latex_frame = QFrame()
        latex_frame.setStyleSheet("QFrame { background-color: #252525; border-radius: 6px; }")
        latex_layout = QHBoxLayout(latex_frame)

        if self.direction == 'forward':
            self.latex_input = LaTeXDisplayWidget(width=4.5, height=1.3)
            self.latex_output = LaTeXDisplayWidget(width=4.5, height=1.3)
        else:
            self.latex_input = LaTeXDisplayWidget(width=4.5, height=1.3)
            self.latex_output = LaTeXDisplayWidget(width=4.5, height=1.3)

        # Arrow label between the two
        arrow_label = QLabel("  -->  ")
        arrow_label.setFont(QFont("Segoe UI", 18, QFont.Weight.Bold))
        arrow_label.setStyleSheet("color: #00bfff;")
        arrow_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        latex_layout.addWidget(self.latex_input, stretch=1)
        latex_layout.addWidget(arrow_label)
        latex_layout.addWidget(self.latex_output, stretch=1)
        layout.addWidget(latex_frame)

        # --- Time domain plot ---
        self.time_plot = TimeDomainPlot()
        layout.addWidget(self.time_plot)

        # --- S-domain plot (frequency response + pole-zero) ---
        self.s_domain_plot = SDomainPlot()
        layout.addWidget(self.s_domain_plot)

        scroll.setWidget(scroll_content)
        main_layout.addWidget(scroll)

        # --- Connect signals ---
        self.compute_btn.clicked.connect(self._on_compute)
        self.input_field.returnPressed.connect(self._on_compute)
        self.preset_combo.currentIndexChanged.connect(self._on_preset_selected)

    def _on_preset_selected(self, index):
        expr_text = self.preset_combo.itemData(index)
        if expr_text:
            self.input_field.setText(expr_text)

    def _on_compute(self):
        text = self.input_field.text().strip()
        if not text:
            self._show_error("Please enter an expression.")
            return

        self._show_status("Computing...", "#ffcc00")
        self.compute_btn.setEnabled(False)

        variable = 't' if self.direction == 'forward' else 's'
        try:
            expr = parse_expression(text, variable)
        except ValueError as e:
            self._show_error(str(e))
            self.compute_btn.setEnabled(True)
            return

        if self.direction == 'forward':
            func = forward_laplace
        else:
            func = inverse_laplace

        self._worker = ComputeWorker(func, (expr,), timeout=15)
        self._worker.finished.connect(self._on_result)
        self._worker.error.connect(self._on_compute_error)
        self._worker.start()

    def _on_result(self, result: TransformResult):
        self.compute_btn.setEnabled(True)
        self._worker = None

        if not result.success:
            self._show_error(result.error_message)
            # Still show the input LaTeX
            input_label = "f(t) =" if self.direction == 'forward' else "F(s) ="
            self.latex_input.set_latex(sanitize_latex(result.latex_original), input_label)
            self.latex_output.clear()
            return

        self._show_status("Done!", "#44ff44")

        # Update LaTeX displays
        if self.direction == 'forward':
            self.latex_input.set_latex(sanitize_latex(result.latex_original), "f(t) =")
            self.latex_output.set_latex(sanitize_latex(result.latex_transformed), "F(s) =")
        else:
            self.latex_input.set_latex(sanitize_latex(result.latex_original), "F(s) =")
            self.latex_output.set_latex(sanitize_latex(result.latex_transformed), "f(t) =")

        # Plot time domain
        if self.direction == 'forward':
            time_expr = result.original_expr
            title_latex = sanitize_latex(result.latex_original)
            label = "f(t)"
        else:
            time_expr = result.transformed_expr
            title_latex = sanitize_latex(result.latex_transformed)
            label = "f(t)"

        try:
            t_start, t_end = auto_time_range(time_expr)
            t_vals, y_vals, delta_info = evaluate_time_domain(time_expr, t_start, t_end)
            self.time_plot.plot_function(t_vals, y_vals, title_latex, delta_info, label)
        except Exception as e:
            self._show_status(f"Warning: Could not plot time domain: {e}", "#ffaa00")

        # Plot S-domain (frequency response + pole-zero)
        s_expr = result.transformed_expr if self.direction == 'forward' else result.original_expr
        try:
            omega, mag = evaluate_frequency_response(s_expr)
            self.s_domain_plot.plot_frequency_response(omega, mag)
        except Exception:
            pass

        self.s_domain_plot.plot_pole_zero(
            result.poles, result.zeros, result.pole_multiplicities,
        )

    def _on_compute_error(self, msg):
        self.compute_btn.setEnabled(True)
        self._worker = None
        self._show_error(msg)

    def _show_error(self, msg):
        self.status_label.setText(msg)
        self.status_label.setStyleSheet("color: #ff5555; font-size: 12px; padding: 4px;")

    def _show_status(self, msg, color="#cccccc"):
        self.status_label.setText(msg)
        self.status_label.setStyleSheet(f"color: {color}; font-size: 12px; padding: 4px;")


class LaplaceMainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Laplace Transform Analyzer")
        self.resize(1100, 900)
        self.setStyleSheet(DARK_STYLE)

        # Central widget with tabs
        tabs = QTabWidget()
        tabs.setDocumentMode(True)

        self.forward_tab = TransformTab(direction='forward')
        self.inverse_tab = TransformTab(direction='inverse')

        tabs.addTab(self.forward_tab, "  Forward Transform  (t -> s)  ")
        tabs.addTab(self.inverse_tab, "  Inverse Transform  (s -> t)  ")

        self.setCentralWidget(tabs)

        # Menu bar
        menu = self.menuBar()
        menu.setStyleSheet(
            "QMenuBar { background-color: #2b2b2b; color: #cccccc; }"
            "QMenuBar::item:selected { background-color: #3a3a3a; }"
            "QMenu { background-color: #2b2b2b; color: #cccccc; }"
            "QMenu::item:selected { background-color: #3a3a3a; }"
        )

        file_menu = menu.addMenu("File")
        quit_action = file_menu.addAction("Quit")
        quit_action.triggered.connect(self.close)

        help_menu = menu.addMenu("Help")
        about_action = help_menu.addAction("About")
        about_action.triggered.connect(self._show_about)

        usage_action = help_menu.addAction("Usage Guide")
        usage_action.triggered.connect(self._show_usage)

    def _show_about(self):
        QMessageBox.about(
            self,
            "About Laplace Transform Analyzer",
            "<h3>Laplace Transform Analyzer</h3>"
            "<p>A tool for analyzing Laplace transform applications "
            "in complex waveforms.</p>"
            "<p>Powered by SymPy, Matplotlib, and PyQt5.</p>"
        )

    def _show_usage(self):
        QMessageBox.information(
            self,
            "Usage Guide",
            "<h3>Input Syntax</h3>"
            "<ul>"
            "<li><b>Multiplication:</b> use <code>*</code> (e.g., <code>3*t</code>)</li>"
            "<li><b>Powers:</b> use <code>**</code> or <code>^</code> (e.g., <code>t^2</code>)</li>"
            "<li><b>Functions:</b> sin, cos, tan, exp, log, sqrt, sinh, cosh, tanh</li>"
            "<li><b>Step function:</b> <code>Heaviside(t)</code> or <code>u(t)</code></li>"
            "<li><b>Impulse:</b> <code>DiracDelta(t)</code> or <code>delta(t)</code></li>"
            "<li><b>Piecewise:</b> <code>Piecewise((expr1, cond1), (expr2, True))</code></li>"
            "<li><b>Constants:</b> pi, e, E</li>"
            "</ul>"
            "<h3>Examples</h3>"
            "<ul>"
            "<li><code>sin(3*t) + exp(-2*t)*cos(t)</code></li>"
            "<li><code>t^2 * exp(-t)</code></li>"
            "<li><code>Heaviside(t) - Heaviside(t-2)</code></li>"
            "<li><code>1/(s^2 + 4)</code></li>"
            "</ul>"
        )
