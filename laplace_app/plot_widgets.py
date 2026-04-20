import numpy as np
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from PyQt5.QtWidgets import QVBoxLayout, QWidget


class MplCanvas(FigureCanvasQTAgg):
    def __init__(self, parent=None, width=8, height=3.5, dpi=100):
        self.fig = Figure(figsize=(width, height), dpi=dpi, facecolor='#2b2b2b')
        self.axes = self.fig.add_subplot(111)
        self._style_axes(self.axes)
        super().__init__(self.fig)
        self.setMinimumHeight(int(height * dpi * 0.6))

    def _style_axes(self, ax):
        ax.set_facecolor('#1e1e1e')
        ax.tick_params(colors='#cccccc')
        ax.xaxis.label.set_color('#cccccc')
        ax.yaxis.label.set_color('#cccccc')
        ax.title.set_color('#e0e0e0')
        for spine in ax.spines.values():
            spine.set_color('#555555')
        ax.grid(True, alpha=0.3, color='#666666')


class TimeDomainPlot(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.canvas = MplCanvas(self, width=9, height=3.5)
        self.toolbar = NavigationToolbar2QT(self.canvas, self)
        self.toolbar.setStyleSheet("background-color: #2b2b2b; color: #cccccc;")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.toolbar)
        layout.addWidget(self.canvas)

    def plot_function(self, t_vals, y_vals, title_latex="", delta_info=None, label="f(t)"):
        ax = self.canvas.axes
        ax.clear()
        self.canvas._style_axes(ax)

        ax.plot(t_vals, y_vals, color='#00bfff', linewidth=1.8, label=label)

        if delta_info:
            for loc, coeff in delta_info:
                ax.annotate(
                    '', xy=(loc, coeff * 0.8), xytext=(loc, 0),
                    arrowprops=dict(arrowstyle='->', color='#ff6347', lw=2.5),
                )
                ax.plot(loc, 0, 'o', color='#ff6347', markersize=6)
                ax.text(
                    loc, coeff * 0.85, f'{coeff:.1f}' + r'$\delta$',
                    color='#ff6347', fontsize=10, ha='center',
                )

        ax.set_xlabel('t (seconds)', fontsize=11)
        ax.set_ylabel(label, fontsize=11)
        ax.axhline(y=0, color='#888888', linewidth=0.5)
        ax.axvline(x=0, color='#888888', linewidth=0.5)

        if title_latex:
            try:
                ax.set_title(r'$' + title_latex + r'$', fontsize=13, pad=10)
                self.canvas.fig.tight_layout()
                self.canvas.draw()
                return
            except Exception:
                ax.set_title(title_latex, fontsize=13, pad=10)

        self.canvas.fig.tight_layout()
        self.canvas.draw()

    def clear_plot(self):
        self.canvas.axes.clear()
        self.canvas._style_axes(self.canvas.axes)
        self.canvas.draw()


class SDomainPlot(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.canvas_fig = Figure(figsize=(9, 3.5), dpi=100, facecolor='#2b2b2b')
        self.ax_freq = self.canvas_fig.add_subplot(121)
        self.ax_pz = self.canvas_fig.add_subplot(122)

        for ax in (self.ax_freq, self.ax_pz):
            ax.set_facecolor('#1e1e1e')
            ax.tick_params(colors='#cccccc')
            ax.xaxis.label.set_color('#cccccc')
            ax.yaxis.label.set_color('#cccccc')
            ax.title.set_color('#e0e0e0')
            for spine in ax.spines.values():
                spine.set_color('#555555')
            ax.grid(True, alpha=0.3, color='#666666')

        self.canvas = FigureCanvasQTAgg(self.canvas_fig)
        self.canvas.setMinimumHeight(280)
        self.toolbar = NavigationToolbar2QT(self.canvas, self)
        self.toolbar.setStyleSheet("background-color: #2b2b2b; color: #cccccc;")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.toolbar)
        layout.addWidget(self.canvas)

    def plot_frequency_response(self, omega, magnitude):
        ax = self.ax_freq
        ax.clear()
        ax.set_facecolor('#1e1e1e')
        ax.tick_params(colors='#cccccc')
        ax.xaxis.label.set_color('#cccccc')
        ax.yaxis.label.set_color('#cccccc')
        ax.title.set_color('#e0e0e0')
        for spine in ax.spines.values():
            spine.set_color('#555555')
        ax.grid(True, alpha=0.3, color='#666666')

        valid = magnitude[np.isfinite(magnitude)]
        if len(valid) > 0 and np.max(valid) > 0:
            ax.semilogx(omega, magnitude, color='#ff9f43', linewidth=1.8)
            if np.max(valid) / max(np.min(valid[valid > 0]), 1e-15) > 100:
                ax.set_yscale('log')
        else:
            ax.semilogx(omega, magnitude, color='#ff9f43', linewidth=1.8)

        ax.set_title(r'$|F(j\omega)|$', fontsize=12, pad=8)
        ax.set_xlabel(r'$\omega$ (rad/s)', fontsize=10)
        ax.set_ylabel('Magnitude', fontsize=10)

    def plot_pole_zero(self, poles, zeros, multiplicities=None):
        ax = self.ax_pz
        ax.clear()
        ax.set_facecolor('#1e1e1e')
        ax.tick_params(colors='#cccccc')
        ax.xaxis.label.set_color('#cccccc')
        ax.yaxis.label.set_color('#cccccc')
        ax.title.set_color('#e0e0e0')
        for spine in ax.spines.values():
            spine.set_color('#555555')
        ax.grid(True, alpha=0.3, color='#666666')

        if multiplicities is None:
            multiplicities = {}

        ax.axvline(x=0, color='#888888', linewidth=0.5, linestyle='--')
        ax.axhline(y=0, color='#888888', linewidth=0.5, linestyle='--')

        if poles:
            pr = [p.real for p in poles]
            pi_ = [p.imag for p in poles]
            ax.scatter(pr, pi_, marker='x', color='#ff4444', s=120, linewidths=2.5, zorder=5, label='Poles')
            for p in poles:
                mult = multiplicities.get(p, 1)
                if mult > 1:
                    ax.annotate(
                        str(mult), (p.real, p.imag),
                        textcoords="offset points", xytext=(8, 8),
                        fontsize=10, color='#ff4444', fontweight='bold',
                    )

        if zeros:
            zr = [z.real for z in zeros]
            zi = [z.imag for z in zeros]
            ax.scatter(zr, zi, marker='o', facecolors='none', edgecolors='#44aaff',
                       s=120, linewidths=2.5, zorder=5, label='Zeros')

        ax.set_title('Pole-Zero Map', fontsize=12, pad=8)
        ax.set_xlabel('Re(s)', fontsize=10)
        ax.set_ylabel('Im(s)', fontsize=10)
        if poles or zeros:
            ax.legend(fontsize=9, facecolor='#2b2b2b', edgecolor='#555555',
                      labelcolor='#cccccc', loc='best')

        self.canvas_fig.tight_layout()
        self.canvas.draw()

    def clear_plot(self):
        for ax in (self.ax_freq, self.ax_pz):
            ax.clear()
        self.canvas.draw()


class LaTeXDisplayWidget(QWidget):
    def __init__(self, parent=None, width=4.5, height=1.2):
        super().__init__(parent)
        self.canvas_fig = Figure(figsize=(width, height), dpi=100, facecolor='#1e1e1e')
        self.ax = self.canvas_fig.add_subplot(111)
        self.ax.set_facecolor('#1e1e1e')
        self.ax.axis('off')

        self.canvas = FigureCanvasQTAgg(self.canvas_fig)
        self.canvas.setMinimumHeight(int(height * 80))

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.canvas)

    def set_latex(self, latex_str: str, label: str = ""):
        self.ax.clear()
        self.ax.set_facecolor('#1e1e1e')
        self.ax.axis('off')

        if label:
            self.ax.text(
                0.5, 0.85, label, fontsize=10, ha='center', va='top',
                transform=self.ax.transAxes, color='#999999',
            )

        if not latex_str:
            self.canvas.draw()
            return

        # Handle piecewise expressions that use \begin{cases}
        if '\\begin{cases}' in latex_str:
            self._render_piecewise(latex_str, label)
            return

        try:
            self.ax.text(
                0.5, 0.4, r'$' + latex_str + r'$',
                fontsize=15, ha='center', va='center',
                transform=self.ax.transAxes, color='#e0e0e0',
            )
            self.canvas_fig.tight_layout()
            self.canvas.draw()
        except Exception:
            # Fallback to plain text if mathtext can't parse the LaTeX
            self.ax.clear()
            self.ax.set_facecolor('#1e1e1e')
            self.ax.axis('off')
            if label:
                self.ax.text(
                    0.5, 0.85, label, fontsize=10, ha='center', va='top',
                    transform=self.ax.transAxes, color='#999999',
                )
            self.ax.text(
                0.5, 0.4, latex_str,
                fontsize=11, ha='center', va='center',
                transform=self.ax.transAxes, color='#e0e0e0',
                family='monospace',
            )
            self.canvas.draw()

    def _render_piecewise(self, latex_str: str, label: str):
        # Extract pieces from cases environment
        import re
        pieces = re.findall(r'(.+?)&.*?\\text\{for\}\s*(.+?)\\\\', latex_str)
        if not pieces:
            pieces = re.findall(r'(.+?)&.*?(.+?)\\\\', latex_str)

        y_pos = 0.7
        for val, cond in pieces:
            val = val.strip().rstrip('&')
            cond = cond.strip()
            try:
                line = r'$' + val + r'$  for  $' + cond + r'$'
                self.ax.text(
                    0.5, y_pos, line,
                    fontsize=11, ha='center', va='center',
                    transform=self.ax.transAxes, color='#e0e0e0',
                )
            except Exception:
                self.ax.text(
                    0.5, y_pos, f"{val} for {cond}",
                    fontsize=11, ha='center', va='center',
                    transform=self.ax.transAxes, color='#e0e0e0',
                    family='monospace',
                )
            y_pos -= 0.25

        self.canvas_fig.tight_layout()
        self.canvas.draw()

    def clear(self):
        self.ax.clear()
        self.ax.set_facecolor('#1e1e1e')
        self.ax.axis('off')
        self.canvas.draw()
