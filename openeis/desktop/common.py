"""Shared desktop widgets: background worker, plot canvas, parameter table."""
from __future__ import annotations

import inspect
import re
import traceback

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import QObject, QRunnable, Qt, Signal
from PySide6.QtWidgets import (QAbstractItemView, QHeaderView, QLabel, QSizePolicy,
                               QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from .. import plotting as P  # noqa: F401  (applies the shared matplotlib style)
from ..circuits import Circuit, pretty_param
from ..fitting import FitResult, default_bounds


# ------------------------------------------------------------------ worker

class WorkerSignals(QObject):
    finished = Signal(object)
    error = Signal(str)
    progress = Signal(int, int)


class Worker(QRunnable):
    """Run fn(*args, **kwargs) in the thread pool. If fn accepts `progress`,
    a callback is passed that emits progress(i, n)."""

    def __init__(self, fn, *args, **kwargs):
        super().__init__()
        self.fn, self.args, self.kwargs = fn, args, kwargs
        self.signals = WorkerSignals()
        try:
            if "progress" in inspect.signature(fn).parameters:
                self.kwargs["progress"] = lambda i, n: self.signals.progress.emit(i, n)
        except (TypeError, ValueError):
            pass

    def run(self):
        try:
            out = self.fn(*self.args, **self.kwargs)
        except Exception:  # noqa: BLE001
            self.signals.error.emit(traceback.format_exc())
        else:
            self.signals.finished.emit(out)


# ------------------------------------------------------------------ canvas

def nav_active(toolbar) -> bool:
    """True while the matplotlib toolbar is in zoom or pan mode."""
    m = getattr(toolbar, "mode", "")
    return bool(getattr(m, "value", m))


class PlotCanvas(QWidget):
    """Matplotlib figure with the zoom/pan/save toolbar."""

    instances = []          # every canvas, so a theme change can recolour them all

    def __init__(self, parent=None, figsize=(6, 4), toolbar=True):
        super().__init__(parent)
        PlotCanvas.instances.append(self)
        self.fig = Figure(figsize=figsize, layout="constrained", facecolor=P.SURFACE)
        self.canvas = FigureCanvasQTAgg(self.fig)
        self.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        # No toolbar: the canvas is driven by the mouse instead.
        #   wheel = zoom about the cursor, double-click = reset view,
        #   right-click = save the figure.
        self.toolbar = None
        self.canvas.mpl_connect("scroll_event", self._wheel)
        self.canvas.mpl_connect("button_press_event", self._press)
        lay.addWidget(self.canvas)

    def _wheel(self, ev):
        ax = ev.inaxes
        if ax is None or ev.xdata is None:
            return
        k = 1 / 1.25 if ev.button == "up" else 1.25
        for get, setl, c, scale in ((ax.get_xlim, ax.set_xlim, ev.xdata, ax.get_xscale()),
                                    (ax.get_ylim, ax.set_ylim, ev.ydata, ax.get_yscale())):
            lo, hi = get()
            if scale == "log" and lo > 0 and hi > 0 and c > 0:
                L, H, C = np.log10(lo), np.log10(hi), np.log10(c)
                setl(10 ** (C + (L - C) * k), 10 ** (C + (H - C) * k))
            else:
                setl(c + (lo - c) * k, c + (hi - c) * k)
        self.canvas.draw_idle()

    def _press(self, ev):
        if ev.dblclick and ev.button == 1:
            for ax in self.fig.axes:
                ax.relim()
                ax.autoscale()
            self.canvas.draw_idle()
        elif ev.button == 3:
            from PySide6.QtGui import QCursor
            from PySide6.QtWidgets import QMenu
            m = QMenu(self)
            m.addAction("Reset view", lambda: self._press(type("E", (), {"dblclick": True, "button": 1})()))
            m.addAction("Save figure…", self.save_dialog)
            m.exec(QCursor.pos())

    def save_dialog(self):
        from PySide6.QtWidgets import QFileDialog
        path, _ = QFileDialog.getSaveFileName(self, "Save figure", "figure.png",
                                              "PNG (*.png);;SVG (*.svg);;PDF (*.pdf)")
        if path:
            self.fig.savefig(path)

    def apply_theme(self):
        self.fig.set_facecolor(P.SURFACE)
        self.canvas.setStyleSheet(f"background: {P.SURFACE};")

    @classmethod
    def retheme_all(cls):
        alive = []
        for c in cls.instances:
            try:
                c.apply_theme()
                alive.append(c)
            except RuntimeError:        # widget already deleted (closed dialog)
                pass
        cls.instances = alive

    def clear(self):
        self.fig.clear()

    def draw(self):
        self.canvas.draw_idle()

    def message(self, text):
        self.fig.clear()
        ax = self.fig.add_subplot(111)
        ax.axis("off")
        ax.text(0.5, 0.5, text, ha="center", va="center", color=P.INK2, wrap=True,
                transform=ax.transAxes)
        self.draw()


# ------------------------------------------------------------------ helpers

_SUP = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
_UNSUP = str.maketrans("⁻⁰¹²³⁴⁵⁶⁷⁸⁹−", "-0123456789-")


def sci(v, digits=3):
    """Number as written in papers: 3.47 × 10⁻¹¹ (plain for 1e-3 ≤ |v| < 1e5)."""
    if v is None:
        return ""
    try:
        v = float(v)
    except (TypeError, ValueError):
        return str(v)
    if not np.isfinite(v):
        return ""
    if v == 0:
        return "0"
    if 1e-3 <= abs(v) < 1e5:
        return f"{v:.{digits}g}"
    e = int(np.floor(np.log10(abs(v))))
    m = v / 10 ** e
    if round(abs(m), digits - 1) >= 10:          # 9.999 -> 10.0: move to next power
        m, e = m / 10, e + 1
    return f"{m:.{digits - 1}f} × 10{str(e).translate(_SUP)}"


def pm(x, err):
    """Value ± error rounded to 2 significant figures of the error: 0.3803 ± 0.0004."""
    if err is None or not np.isfinite(err) or err <= 0:
        return sci(x)
    d = int(np.clip(1 - np.floor(np.log10(err)), 0, 8))
    if 1e-3 <= abs(x) < 1e5:
        return f"{x:.{d}f} ± {err:.{d}f}"
    e = int(np.floor(np.log10(abs(x))))
    d = int(np.clip(1 - np.floor(np.log10(err / 10 ** e)), 0, 8))
    return f"({x / 10 ** e:.{d}f} ± {err / 10 ** e:.{d}f}) × 10{str(e).translate(_SUP)}"


def fmt(v, digits=4):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return ""
    return sci(v, digits)


_SCI_RE = re.compile(r"^\s*([-+]?[0-9]*[.,]?[0-9]+)\s*[x×*·]\s*10\s*\^?\s*\(?\s*([-+]?[0-9]+)\s*\)?\s*$")


def parse_float(text):
    """Reads 3.47e-11, 3,47e-11, 3.47 × 10⁻¹¹, 3.47x10^-11 and 3.47*10^(-11)."""
    t = str(text).strip().translate(_UNSUP)
    m = _SCI_RE.match(t)
    try:
        if m:
            v = float(m.group(1).replace(",", ".")) * 10.0 ** int(m.group(2))
        else:
            v = float(t.replace(",", "."))
        return v if np.isfinite(v) else None
    except ValueError:
        return None


def pretty_unit(u: str) -> str:
    """'Ohm' -> Ω, 'F s^(n-1)' -> F sⁿ⁻¹, 'Ohm s^-0.5' -> Ω s⁻⁰·⁵."""
    if not u:
        return ""
    t = u.replace("Ohm", "Ω")
    sup = str.maketrans("-0123456789n.()", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹ᵃ·⁽⁾")
    t = re.sub(r"\^\(([^)]*)\)", lambda m: m.group(1).translate(sup), t)
    t = re.sub(r"\^(-?[0-9.]+)", lambda m: m.group(1).translate(sup), t)
    return t


def readonly_item(text, align_right=False):
    it = QTableWidgetItem(text)
    it.setFlags(it.flags() & ~Qt.ItemIsEditable)
    if align_right:
        it.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
    return it


def hint(text):
    lab = QLabel(text)
    lab.setWordWrap(True)
    lab.setProperty("role", "hint")
    return lab


# ------------------------------------------------------------------ parameter table

class ParamTable(QTableWidget):
    """Editable parameter grid: value, min, max, fixed, error, unit."""

    COLS = ["Parameter", "Value", "Min", "Max", "Fixed", "Error %", "Unit"]

    def __init__(self, parent=None):
        super().__init__(0, len(self.COLS), parent)
        self.setHorizontalHeaderLabels(self.COLS)
        self.verticalHeader().setVisible(False)
        self.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.horizontalHeader().setStretchLastSection(True)
        self.setSelectionMode(QAbstractItemView.SingleSelection)
        self.circuit: Circuit | None = None

    def set_circuit(self, circuit: Circuit, Z=None, result: FitResult | None = None,
                    keep_bounds=True):
        same = self.circuit is not None and circuit.string == self.circuit.string
        old = self.bounds_dict() if (keep_bounds and same) else {}
        # without a fit for this spectrum, keep the values already in the table
        # so they can seed a refinement ("fit this one like the last one")
        old_vals = dict(zip(self.circuit.param_names, self.values())) if same else {}
        old_fixed = self.fixed_names() if same else set()
        self.circuit = circuit
        self.blockSignals(True)
        self.setRowCount(circuit.n_params)
        bounds = default_bounds(circuit, Z) if Z is not None else [(None, None)] * circuit.n_params
        for i, (name, unit) in enumerate(zip(circuit.param_names, circuit.param_units)):
            lo, hi = old.get(name, (None, None))
            lo = bounds[i][0] if lo is None else lo
            hi = bounds[i][1] if hi is None else hi
            val = err = None
            fixed = False
            if result is not None and result.circuit.string == circuit.string:
                val = float(result.params[i])
                fixed = name in result.fixed
                err = None if fixed else float(result.rel_err[name])
            else:
                val = old_vals.get(name)
                fixed = name in old_fixed
            it0 = readonly_item(pretty_param(name))
            it0.setToolTip(name)                 # the internal name, as in CSV exports
            self.setItem(i, 0, it0)
            self.setItem(i, 1, QTableWidgetItem(fmt(val, 5)))
            self.setItem(i, 2, QTableWidgetItem(fmt(lo, 3)))
            self.setItem(i, 3, QTableWidgetItem(fmt(hi, 3)))
            chk = QTableWidgetItem()
            chk.setFlags(Qt.ItemIsUserCheckable | Qt.ItemIsEnabled)
            chk.setCheckState(Qt.Checked if fixed else Qt.Unchecked)
            self.setItem(i, 4, chk)
            at_b = result is not None and name in getattr(result, "at_bound", [])
            txt = "at bound" if at_b else ("" if err is None or not np.isfinite(err) else f"{err:.1f}")
            e = readonly_item(txt, True)
            if at_b or (err is not None and np.isfinite(err) and err > 50):
                e.setForeground(Qt.red)
            self.setItem(i, 5, e)
            self.setItem(i, 6, readonly_item(pretty_unit(unit)))
        self.blockSignals(False)

    def values(self):
        return [parse_float(self.item(i, 1).text()) for i in range(self.rowCount())]

    def apply_values(self, values: dict, fixed=()):
        """Put saved starting values (and fixed ticks) into the table."""
        if self.circuit is None:
            return
        self.blockSignals(True)
        for i, name in enumerate(self.circuit.param_names):
            if name in values and values[name] is not None:
                self.item(i, 1).setText(fmt(values[name], 5))
            if name in fixed:
                self.item(i, 4).setCheckState(Qt.Checked)
        self.blockSignals(False)

    def bounds(self):
        out = []
        for i in range(self.rowCount()):
            out.append((parse_float(self.item(i, 2).text()), parse_float(self.item(i, 3).text())))
        return out

    def bounds_dict(self):
        if self.circuit is None:
            return {}
        return dict(zip(self.circuit.param_names, self.bounds()))

    def fixed_names(self):
        return {name for i, name in enumerate(self.circuit.param_names)
                if self.item(i, 4) is not None and self.item(i, 4).checkState() == Qt.Checked}

    def fixed(self):
        out = {}
        for i, name in enumerate(self.circuit.param_names):
            if self.item(i, 4).checkState() == Qt.Checked:
                v = parse_float(self.item(i, 1).text())
                if v is None:
                    raise ValueError(f"Give a value for fixed parameter {name}")
                out[name] = v
        return out

    def resolved_bounds(self, Z):
        """Table bounds with blanks filled from the defaults."""
        defaults = default_bounds(self.circuit, Z)
        res = []
        for (lo, hi), (dlo, dhi) in zip(self.bounds(), defaults):
            lo = dlo if lo is None or lo <= 0 else lo
            hi = dhi if hi is None or hi <= lo else hi
            res.append((lo, hi))
        return res
