"""The analysis tabs of the desktop app."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.widgets import RectangleSelector
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout,
                               QFrame,
                               QGridLayout, QGroupBox, QHBoxLayout, QHeaderView, QLabel,
                               QLineEdit, QListWidget, QListWidgetItem, QMessageBox,
                               QPlainTextEdit, QPushButton, QScrollArea, QSpinBox, QSplitter,
                               QTableWidget, QVBoxLayout, QWidget)

from .. import plotting as P
from ..analysis import bootstrap, information_criteria, rank_models
from ..circuits import CANDIDATES, PRESETS, Circuit, CircuitError, plain_column
from ..drt import compute_drt, select_lambda
from ..fitting import fit
from ..kk import kk_filter, lin_kk, zhit
from ..library import CATEGORIES, MODELS
from ..readers import Spectrum
from ..schematic import draw_circuit
from ..series import arrhenius, fit_series, results_table, vft
from ..transforms import REPRESENTATIONS, representation
from .common import ParamTable, PlotCanvas, fmt, hint, nav_active, parse_float, pm, readonly_item, sci

def active_kw():
    """Marker style for active data points (edge matches the current theme surface)."""
    return dict(ms=P.GRAPH["marker_size"], mec=P.SURFACE, mew=0.5, ls="none", marker="o")


def masked_kw():
    return dict(ms=P.GRAPH["marker_size"] + 0.5, color=P.MASKED, ls="none", marker="x", mew=1.0)


def scroll(widget):
    sa = QScrollArea()
    sa.setWidgetResizable(True)
    sa.setWidget(widget)
    sa.setMinimumWidth(330)
    return sa


def zoom_to_arcs(ax, Z):
    i = P.spur_onset(Z)
    if i is None:
        ax.set_aspect("equal", adjustable="datalim")
        return
    xmax = 1.25 * Z.real[i]
    xmin = min(0.0, Z.real.min())
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(min(0.0, (-Z.imag).min()), xmax - xmin)
    ax.set_aspect("equal", adjustable="box")


class Panel(QWidget):
    def __init__(self, win):
        super().__init__()
        self.win = win

    def refresh(self):
        pass


# ======================================================================= Data

class DataPanel(Panel):
    """Plots in any representation, point masking."""

    def __init__(self, win):
        super().__init__(win)
        ctrl = QWidget()
        cl = QVBoxLayout(ctrl)

        g = QGroupBox("Display")
        f = QFormLayout(g)
        self.kind = QComboBox()
        self.kind.addItems(REPRESENTATIONS)
        self.overlay = QCheckBox("Overlay all selected spectra")
        self.show_fit = QCheckBox("Show fit if available")
        self.show_fit.setChecked(True)
        self.zoom = QCheckBox("Nyquist: zoom to arcs")
        self.zoom.setChecked(True)
        f.addRow("Plot", self.kind)
        f.addRow(self.overlay)
        f.addRow(self.show_fit)
        f.addRow(self.zoom)
        cl.addWidget(g)

        g = QGroupBox("Mask points (masked points are kept, just not used)")
        v = QVBoxLayout(g)
        self.tool = QComboBox()
        self.tool.addItems(["Off", "Click toggles a point", "Box deactivates", "Box activates"])
        v.addWidget(self.tool)
        row = QHBoxLayout()
        self.fmin = QLineEdit()
        self.fmin.setPlaceholderText("f min (Hz)")
        self.fmax = QLineEdit()
        self.fmax.setPlaceholderText("f max (Hz)")
        row.addWidget(self.fmin)
        row.addWidget(self.fmax)
        v.addLayout(row)
        b = QPushButton("Keep only this frequency range")
        b.clicked.connect(self.apply_range)
        v.addWidget(b)
        b2 = QPushButton("Deactivate inductive points (Z″ > 0)")
        b2.clicked.connect(self.drop_inductive)
        v.addWidget(b2)
        b3 = QPushButton("Find bad points with Lin-KK")
        b3.setToolTip("Deactivates isolated spikes (e.g. 50 Hz pickup) one at a time.")
        b3.clicked.connect(self.kk_clean)
        v.addWidget(b3)
        b5 = QPushButton("Deactivate range-switch artefacts")
        b5.setToolTip("Points just after a recorded current/voltage range change that "
                      "Lin-KK finds inconsistent (Solartron SMaRT and ModuLab files).")
        b5.clicked.connect(self.range_clean)
        v.addWidget(b5)
        b4 = QPushButton("Activate all points")
        b4.clicked.connect(self.activate_all)
        v.addWidget(b4)
        self.apply_sel = QCheckBox("Apply buttons to all selected spectra")
        v.addWidget(self.apply_sel)
        cl.addWidget(g)

        g = QGroupBox("Fixture compensation")
        f2 = QFormLayout(g)
        self.c_par = QLineEdit("0")
        self.c_par.setToolTip("Stray capacitance of the holder/leads in parallel with the sample.")
        self.r_ser = QLineEdit("0")
        self.l_ser = QLineEdit("0")
        f2.addRow("Parallel C (pF)", self.c_par)
        f2.addRow("Series R (Ω)", self.r_ser)
        f2.addRow("Series L (nH)", self.l_ser)
        bc = QPushButton("Create compensated copies")
        bc.setToolTip("Adds new spectra with the fixture removed; the originals are kept.")
        bc.clicked.connect(self.compensate)
        f2.addRow(bc)
        cl.addWidget(g)
        self.info = hint("")
        cl.addWidget(self.info)
        cl.addStretch()

        self.plot = PlotCanvas(self, (7, 5))
        sp = QSplitter()
        sp.addWidget(scroll(ctrl))
        sp.addWidget(self.plot)
        sp.setStretchFactor(1, 1)
        QVBoxLayout(self).addWidget(sp)

        for w in (self.kind, self.tool):
            w.currentIndexChanged.connect(self.refresh)
        for w in (self.overlay, self.show_fit, self.zoom):
            w.toggled.connect(self.refresh)
        self.plot.canvas.mpl_connect("button_press_event", self.on_click)
        self._selector = None
        self._xy = None

    def targets(self):
        return self.win.selected() if self.apply_sel.isChecked() else [self.win.current()]

    def apply_range(self):
        lo, hi = parse_float(self.fmin.text()), parse_float(self.fmax.text())
        for s in filter(None, self.targets()):
            s.mask[:] = False
            s.set_range(lo, hi, True)
        self.win.data_changed()

    def drop_inductive(self):
        for s in filter(None, self.targets()):
            s.mask &= s.Z.imag < 0
        self.win.data_changed()

    def activate_all(self):
        for s in filter(None, self.targets()):
            s.mask[:] = True
        self.win.data_changed()

    def compensate(self):
        from ..transforms import compensate

        C = (parse_float(self.c_par.text()) or 0.0) * 1e-12
        R = parse_float(self.r_ser.text()) or 0.0
        L = (parse_float(self.l_ser.text()) or 0.0) * 1e-9
        if not (C or R or L):
            QMessageBox.information(self, "Compensation", "Enter a parallel C, series R or L.")
            return
        new = []
        for s in filter(None, self.targets()):
            Zc = compensate(s.f, s.Z, C, R, L)
            meta = dict(s.meta, compensation=f"C_par {C * 1e12:g} pF, R_ser {R:g} Ohm, L_ser {L * 1e9:g} nH")
            new.append(Spectrum(f"{s.name} (comp)", s.f.copy(), Zc, s.T_C, meta, s.mask.copy()))
        self.win.add_spectra(new)

    def range_clean(self):
        from ..kk import range_artifacts

        n_total = 0
        for s in filter(None, self.targets()):
            ch = s.meta.get("range_changes_Hz", [])
            if not ch:
                self.win.log(f"{s.name}: no range switches recorded in the file")
                continue
            idx = np.where(s.mask)[0]
            bad = range_artifacts(s.f[idx], s.Z[idx], ch)
            s.mask[idx[bad]] = False
            n_total += int(bad.sum())
            self.win.log(f"{s.name}: range switch at " + ", ".join(f"{x:.4g} Hz" for x in ch)
                         + f"; deactivated {int(bad.sum())} point(s)"
                         + (": " + ", ".join(f"{x:.3g} Hz" for x in s.f[idx[bad]]) if bad.any() else ""))
        self.win.data_changed()

    def kk_clean(self):
        n_total = 0
        for s in filter(None, self.targets()):
            idx = np.where(s.mask)[0]
            bad = kk_filter(s.f[idx], s.Z[idx])
            s.mask[idx[bad]] = False
            n_total += int(bad.sum())
            if bad.any():
                self.win.log(f"{s.name}: deactivated {bad.sum()} point(s) at "
                             + ", ".join(f"{x:.3g} Hz" for x in s.f[idx[bad]]))
        if n_total == 0:
            self.win.log("Lin-KK found no isolated bad points.")
        self.win.data_changed()

    # ---------------------------------------------------------- plotting
    def refresh(self):
        s = self.win.current()
        fig = self.plot.fig
        fig.clear()
        if s is None:
            self.plot.message("Import data (File ▸ Import) or load the demo data.")
            return
        kind = self.kind.currentText()
        geo = (self.win.project.thickness_cm, self.win.project.area_cm2)
        ax = fig.add_subplot(111)
        specs = self.win.selected() if self.overlay.isChecked() else [s]
        temps = [x.T_C for x in specs if x.T_C is not None]
        tmin, tmax = (min(temps), max(temps)) if temps else (0, 1)
        for k, sp in enumerate(specs):
            if len(specs) > 1:
                frac = ((sp.T_C - tmin) / (tmax - tmin) if sp.T_C is not None and tmax > tmin
                        else k / max(len(specs) - 1, 1))
                color = P.SEQ(frac)
            else:
                color = P.BLUE
            x, y, xl, yl, lx, ly = representation(kind, sp.f, sp.Z, *geo)
            m = sp.mask
            lab = f"{sp.T_C:g} °C" if (len(specs) > 1 and sp.T_C is not None) else sp.name
            ax.plot(x[m], y[m], color=color, mfc=color, label=lab, **active_kw())
            if (~m).any():
                ax.plot(x[~m], y[~m], label="masked" if k == 0 else None, **masked_kw())
            for fc in sp.meta.get("range_changes_Hz", []) if len(specs) == 1 else []:
                j = int(np.argmin(np.abs(np.log(sp.f / fc))))
                ax.plot(x[j], y[j], marker="D", ms=9, mfc="none", mec=P.RED, mew=1.4, ls="none",
                        label="range switch")
            fr = self.win.project.fits.get(sp.name)
            if self.show_fit.isChecked() and fr is not None:
                ff = np.logspace(np.log10(sp.f.max()), np.log10(sp.f.min()), 300)
                xf, yf, *_ = representation(kind, ff, fr.circuit.impedance(fr.params, ff), *geo)
                ax.plot(xf, yf, "-", lw=2 if len(specs) == 1 else 1.2,
                        color=P.ORANGE if len(specs) == 1 else color,
                        label="fit" if len(specs) == 1 else None)
            if sp is s:
                self._xy = (x, y, lx, ly)
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        if lx:
            ax.set_xscale("log")
        if ly:
            ax.set_yscale("log")
        if kind.startswith("Nyquist"):
            if self.zoom.isChecked() and not self.overlay.isChecked():
                Zs = s.Z * (geo[1] if "cm²" in kind else 1)
                zoom_to_arcs(ax, Zs)
            else:
                ax.set_aspect("equal", adjustable="datalim")
        if xl.startswith("f /") and kind != "Nyquist":
            pass
        ax.legend(fontsize=8, ncol=2 if len(specs) > 6 else 1)
        ax.set_title(s.name if len(specs) == 1 else f"{len(specs)} spectra", loc="left",
                     fontsize=10)
        self.info.setText(f"{s.n_active} of {s.f.size} points active, "
                          f"{s.f.max():.3g} Hz – {s.f.min():.3g} Hz")
        self._ax = ax
        self._setup_selector()
        self.plot.draw()

    def _setup_selector(self):
        if self._selector is not None:
            self._selector.set_active(False)
            self._selector = None
        if self.tool.currentIndex() in (2, 3):
            self._selector = RectangleSelector(self._ax, self.on_box, useblit=True,
                                               button=[1], interactive=False,
                                               props=dict(facecolor="#2a78d6", alpha=0.15,
                                                          edgecolor="#2a78d6"))

    def on_box(self, e1, e2):
        s = self.win.current()
        if s is None or self._xy is None or nav_active(self.plot.toolbar):
            return
        x, y = self._xy[:2]
        x0, x1 = sorted([e1.xdata, e2.xdata])
        y0, y1 = sorted([e1.ydata, e2.ydata])
        inside = (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)
        s.mask[inside] = self.tool.currentIndex() == 3
        self.win.data_changed()

    def on_click(self, ev):
        if self.tool.currentIndex() != 1 or ev.inaxes is None or nav_active(self.plot.toolbar):
            return
        s = self.win.current()
        if s is None or self._xy is None:
            return
        x, y = self._xy[:2]
        pts = ev.inaxes.transData.transform(np.column_stack([x, y]))
        d = np.hypot(pts[:, 0] - ev.x, pts[:, 1] - ev.y)
        i = int(np.argmin(d))
        if d[i] < 12:
            s.mask[i] = not s.mask[i]
            self.win.log(f"{s.name}: point at {s.f[i]:.4g} Hz "
                         f"{'activated' if s.mask[i] else 'deactivated'}")
            self.win.data_changed()


# ======================================================================= Validity

class ValidityPanel(Panel):
    """Lin-KK and Z-HIT."""

    def __init__(self, win):
        super().__init__(win)
        ctrl = QWidget()
        cl = QVBoxLayout(ctrl)
        g = QGroupBox("Lin-KK (Schönleber 2014)")
        f = QFormLayout(g)
        self.addc = QComboBox()
        self.addc.addItems(["Auto", "Yes", "No"])
        self.addc.setToolTip("Series capacitor for capacitive low-frequency branches. Auto runs "
                             "both and keeps the smaller residual.")
        self.mu = QDoubleSpinBox()
        self.mu.setRange(0.5, 0.95)
        self.mu.setSingleStep(0.05)
        self.mu.setValue(0.85)
        f.addRow("Series capacitor", self.addc)
        f.addRow("μ threshold", self.mu)
        cl.addWidget(g)
        g = QGroupBox("Z-HIT (Ehm 2000)")
        f = QFormLayout(g)
        self.pnoise = QDoubleSpinBox()
        self.pnoise.setRange(0, 5)
        self.pnoise.setSingleStep(0.05)
        self.pnoise.setDecimals(2)
        self.pnoise.setSuffix(" °")
        self.pnoise.setToolTip("Expected phase noise; > 0 smooths the phase before integration.")
        f.addRow("Phase smoothing", self.pnoise)
        cl.addWidget(g)
        self.report = QPlainTextEdit()
        self.report.setReadOnly(True)
        self.report.setMinimumHeight(200)
        cl.addWidget(self.report)
        b_exp = self.b_exp = QPushButton("Export Lin-KK result (PDF + CSV)")
        b_exp.setToolTip("Writes the result shown here to OpenEIS_results next to the data")
        b_exp.clicked.connect(self.export)
        cl.addWidget(b_exp)
        cl.addWidget(hint("Lin-KK residuals that are small (< 1 %) and random mean the "
                          "spectrum is causal, linear and stable. A trend means drift: the "
                          "temperature was not settled or the cell changed during the sweep. "
                          "Z-HIT rebuilds |Z| from the phase; a gap between the two curves "
                          "points to drift in the modulus."))
        cl.addStretch()
        self.plot = PlotCanvas(self, (7, 6))
        sp = QSplitter()
        sp.addWidget(scroll(ctrl))
        sp.addWidget(self.plot)
        self._sp, self.cards = sp, None
        sp.setStretchFactor(1, 1)
        QVBoxLayout(self).addWidget(sp)
        for w in (self.addc,):
            w.currentIndexChanged.connect(self.refresh)
        self.mu.valueChanged.connect(self.refresh)
        self.pnoise.valueChanged.connect(self.refresh)
        self.results, self._running, self._then, self.shown = {}, set(), {}, None

    # Lin-KK and Z-HIT run in a worker thread. Each result carries the key
    # (spectrum name + hash of f, Z and mask) and the settings it was computed
    # with, so a result that arrives after the user switched spectra or changed
    # the mask is stored under its own key and never drawn for another spectrum.

    def enable_cards(self):
        """Modern layout: result and settings as cards above the plots; no side column."""
        from .modern import card

        self._sp.widget(0).hide()
        box = QWidget()
        v = QVBoxLayout(box)
        v.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        row.setSpacing(12)
        self.c_mean = card("Lin-KK mean |residual|", "—", icon_name="kk")
        self.c_max = card("Lin-KK max |residual|", "—", icon_name="bootstrap")
        self.pill = QLabel("")
        self.pill.setObjectName("Pill")
        self.c_mean.layout().itemAt(0).layout().insertWidget(1, self.pill)
        sc = QFrame()
        sc.setObjectName("Card")
        g = QGridLayout(sc)
        g.setContentsMargins(14, 10, 14, 10)
        g.addWidget(QLabel("Series C"), 0, 0)
        g.addWidget(self.addc, 0, 1)
        g.addWidget(QLabel("μ"), 0, 2)
        g.addWidget(self.mu, 0, 3)
        g.addWidget(QLabel("Phase smoothing"), 1, 0)
        g.addWidget(self.pnoise, 1, 1)
        self.b_exp.setText("Export PDF + CSV  →")
        self.b_exp.setObjectName("Dark")
        g.addWidget(self.b_exp, 1, 2, 1, 2)
        self.c_info = card("M / μ / Z-HIT", "—", icon_name="zhit")
        for c in (self.c_mean, self.c_max, self.c_info):
            row.addWidget(c, 2)
        row.addWidget(sc, 3)
        v.addLayout(row)
        v.addSpacing(8)
        bar = QHBoxLayout()
        bar.addWidget(QLabel("Plot"))
        self.view = QComboBox()
        self.view.addItems(["Nyquist", "Bode", "Residuals", "All three"])
        self.view.setToolTip("Which Lin-KK / Z-HIT plot to show")
        self.view.setMinimumWidth(130)
        self.view.currentIndexChanged.connect(lambda _: self.shown is not None and self.draw(self.shown))
        bar.addWidget(self.view)
        bar.addStretch(1)
        v.addLayout(bar)
        v.addWidget(self.plot, 1)
        self._sp.addWidget(box)
        self.cards = True

    def settings(self):
        mode = self.addc.currentText()
        add_c = "auto" if mode == "Auto" else mode == "Yes"
        return (round(self.mu.value(), 4), add_c, round(self.pnoise.value(), 4))

    def _cache_key(self, s):
        from ..validity import spectrum_key

        return spectrum_key(s), self.settings()

    def current_result(self):
        """The result for the selected spectrum, its current mask and settings, or None."""
        s = self.win.current()
        if s is None:
            return None
        return self.results.get(self._cache_key(s))

    def refresh(self):
        s0 = self.win.current()
        if s0 is None or s0.n_active < 8:
            self.plot.message("Select a spectrum with at least 8 active points.")
            self.report.setPlainText("")
            return
        ck = self._cache_key(s0)
        if ck in self.results:
            self.draw(self.results[ck])
            return
        self.report.setPlainText(f"{s0.name}\n\nCalculating Lin-KK and Z-HIT …")
        self.start(s0, ck)

    def start(self, s0, ck, then=None):
        """Run the analysis on a snapshot of s0 in the thread pool."""
        from ..validity import run_validity
        from .common import Worker

        if ck in self._running:
            if then:
                self._then.setdefault(ck, []).append(then)
            return
        self._running.add(ck)
        if then:
            self._then.setdefault(ck, []).append(then)
        mu, add_c, pn = ck[1]
        worker = Worker(run_validity, s0.copy(), mu, add_c, pn)
        self.win._workers.append(worker)

        def done(res, ck=ck, worker=worker):
            self._finish(ck, worker)
            self.results[ck] = res
            while len(self.results) > 200:          # keep memory bounded
                self.results.pop(next(iter(self.results)))
            for fn in self._then.pop(ck, []):
                fn(res)
            cur = self.win.current()
            sh = getattr(self.win, "shell", None)
            if sh is not None and self.win.tabs.currentWidget() is sh.overview:
                sh.overview.refresh()
            if cur is not None and self._cache_key(cur) == ck:
                self.draw(res)
            elif self.win.tabs.currentWidget() is self:
                self.win.log(f"Lin-KK for {res.name} finished after the selection changed; "
                             "result kept for that spectrum and mask.")

        def failed(tb, ck=ck, worker=worker):
            self._finish(ck, worker)
            self._then.pop(ck, None)
            msg = tb.strip().splitlines()[-1]
            self.win.log(f"Lin-KK failed: {msg}")
            cur = self.win.current()
            if cur is not None and self._cache_key(cur) == ck:
                self.report.setPlainText(f"Lin-KK failed: {msg}")

        worker.signals.finished.connect(done)
        worker.signals.error.connect(failed)
        self.win.pool.start(worker)

    def _finish(self, ck, worker):
        self._running.discard(ck)
        if worker in self.win._workers:
            self.win._workers.remove(worker)

    def draw(self, res):
        kk, zh = res.kk, res.zh
        fig = self.plot.fig
        fig.clear()
        view = self.view.currentText() if getattr(self, "view", None) is not None else "All three"
        a1 = a2 = a3 = None
        if view == "Nyquist":
            a1 = fig.add_subplot(111)
        elif view == "Bode":
            a2 = fig.add_subplot(111)
        elif view == "Residuals":
            a3 = fig.add_subplot(111)
        else:
            gs = fig.add_gridspec(2, 2, height_ratios=[1.3, 1])
            a1 = fig.add_subplot(gs[0, 0])
            a2 = fig.add_subplot(gs[0, 1])
            a3 = fig.add_subplot(gs[1, :])
        if a1 is not None:
            # display only: -Z'' on the axis; res.Z keeps the measured sign
            a1.plot(res.Z.real, -res.Z.imag, color=P.BLUE, mfc=P.BLUE, label="data", **active_kw())
            a1.plot(kk.Z_fit.real, -kk.Z_fit.imag, "-", lw=2, color=P.ORANGE, label="Lin-KK")
            a1.set_xlabel("Z′ / Ω")
            a1.set_ylabel("−Z″ / Ω")
            zoom_to_arcs(a1, res.Z)
            a1.legend(fontsize=8)
            a1.set_title(res.name, loc="left", fontsize=9)
        if a2 is not None:
            a2.loglog(res.f, np.abs(res.Z), color=P.BLUE, mfc=P.BLUE, label="|Z| measured",
                      **active_kw())
            a2.loglog(res.f, zh.mod_rec, "-", lw=2, color=P.AQUA, label="|Z| from phase (Z-HIT)")
            a2.set_xlabel("f / Hz")
            a2.set_ylabel("|Z| / Ω")
            a2.legend(fontsize=8)
            if a1 is None:
                a2.set_title(res.name, loc="left", fontsize=9)
        if a3 is not None:
            a3.semilogx(res.f, 100 * kk.res_real, "o-", ms=3.5, lw=1, color=P.BLUE, label="KK Δ real")
            a3.semilogx(res.f, 100 * kk.res_imag, "s-", ms=3.5, lw=1, color=P.ORANGE,
                        label="KK Δ imag")
            a3.semilogx(res.f, 100 * zh.res_mod, "^-", ms=3.5, lw=1, color=P.AQUA,
                        label="Z-HIT Δ|Z|")
            a3.axhline(0, color=P.INK2, lw=0.8)
            lim = max(1.0, 1.2 * 100 * float(np.max(np.abs(np.r_[kk.res_real, kk.res_imag]))))
            a3.set_ylim(-lim, lim)
            a3.set_xlabel("f / Hz")
            a3.set_ylabel("residual / %")
            a3.legend(fontsize=8, ncol=3)
            if a1 is None and a2 is None:
                a3.set_title(res.name, loc="left", fontsize=9)
        self.plot.draw()
        self.shown = res
        if self.cards:
            ok = kk.mean_residual_pct < 1
            self.c_mean.value.setText(f"{kk.mean_residual_pct:.3f} %")
            self.c_max.value.setText(f"{kk.max_residual_pct:.3f} %")
            self.c_info.value.setText(f"{kk.M} / {kk.mu:.2f}")
            self.c_info.caption.setText(f"RC elements / final μ · Z-HIT {zh.mean_residual_pct:.2f} %")
            self.pill.setText("✓ pass" if ok else "check")
            self.pill.setProperty("kind", "pass" if ok else "fail")
            self.pill.style().polish(self.pill)
        self.report.setPlainText(
            f"{res.name}\n{res.n_active} of {res.n_total} points active\n\n"
            + "\n".join(res.summary_lines())
            + "\n  (≈0.5–1 % is normal: Z-HIT is an approximation)")

    def export(self):
        """PDF + CSV of the Lin-KK result for the selected spectrum and mask."""
        s = self.win.current()
        if s is None or s.n_active < 8:
            QMessageBox.information(self, "Export Lin-KK",
                                    "Select a spectrum with at least 8 active points.")
            return
        folder = self.win.export_folder([s])
        if folder is None:
            return
        ck = self._cache_key(s)
        if ck in self.results:
            self._write(self.results[ck], folder)
        else:
            self.start(s, ck, then=lambda res: self._write(res, folder))

    def _write(self, res, folder):
        from ..output import safe_stem, stamp
        from ..report import validity_report
        from ..validity import write_validity_csv

        stem = f"{safe_stem(res.name)}_{stamp()}_LinKK"

        def job():
            folder.mkdir(parents=True, exist_ok=True)
            pdf = validity_report(folder / f"{stem}.pdf", res)
            csv = folder / f"{stem}.csv"
            write_validity_csv(csv, res)
            return [pdf, csv]

        self.win.run_task(job, self.win.report_done, "Exporting Lin-KK result")


# ======================================================================= Fit

class FitPanel(Panel):
    def __init__(self, win):
        super().__init__(win)
        ctrl = QWidget()
        cl = QVBoxLayout(ctrl)
        g = QGroupBox("Model")
        v = QVBoxLayout(g)
        self.preset = QComboBox()
        self.preset.activated.connect(self.use_preset)
        self.fill_presets()
        row = QHBoxLayout()
        row.addWidget(self.preset, 1)
        self.b_lib = QPushButton("Model library…")
        self.b_lib.setToolTip("Browse the circuit library by physical situation.")
        self.b_lib.clicked.connect(self.open_library)
        row.addWidget(self.b_lib)
        v.addLayout(row)
        lab = QLabel("<b>Your circuit</b> — e.g. <code>R1+R2/Q1+W1</code> "
                     "('+' series, '/' parallel, Q = CPE)")
        lab.setWordWrap(True)
        v.addWidget(lab)
        self.circ = QLineEdit(win.project.settings["circuit"])
        self.circ.setPlaceholderText("e.g. R1+R2/Q1+R3/Q2+Q3   or   R1+Q1/(R2+W1)")
        self.circ.setToolTip("Write it as in papers: '+' in series, '/' in parallel ('/' first), "
                             "brackets to group. Q = CPE. Elements: R C L Q W Ws Wo G K Zarc HN "
                             "TLM (and your own), numbered as in EC-Lab: R1, R2 … Q1, Q2 … (renumbered automatically). "
                             "The older form R0-p(R1,CPE1) also works. Press Enter to apply.")
        self.circ.editingFinished.connect(self.circuit_changed)
        v.addWidget(self.circ)
        row = QGridLayout()
        row.setSpacing(6)
        for k, (text, slot, tip) in enumerate((
                ("Build…", self.open_builder, "Build the circuit by clicking elements"),
                ("★ Save", self.save_my_circuit,
                 "Save this circuit (and the table values) to My circuits"),
                ("My circuits…", self.open_my_circuits,
                 "Your saved circuits and elements; export or import to share"),
                ("New element…", self.new_element,
                 "Define your own element from a formula, e.g. for MIEC models"),
                ("Fit window ⧉", self.open_fit_window,
                 "Floating fit window (like EC-Lab Z Fit) you can move anywhere"))):
            b = QPushButton(text)
            b.setToolTip(tip)
            b.clicked.connect(slot)
            row.addWidget(b, k // 2, k % 2)
        v.addLayout(row)
        self.circ_err = QLabel("")
        self.circ_err.setProperty("role", "error")
        self.circ_err.setWordWrap(True)
        v.addWidget(self.circ_err)
        self.schem = PlotCanvas(self, (4, 1.4), toolbar=False)
        self.schem.setMinimumHeight(120)
        v.addWidget(self.schem)
        row = QHBoxLayout()
        b_img = QPushButton("Save circuit image…")
        b_img.setToolTip("PNG, SVG or PDF of the circuit with the fitted values")
        b_img.clicked.connect(self.save_circuit_image)
        self.b_assign = QPushButton("Use for selected spectra")
        self.b_assign.setToolTip("Assign this circuit to all selected spectra (each spectrum "
                                 "keeps its own circuit)")
        self.b_assign.clicked.connect(self.assign_selected)
        row.addWidget(b_img)
        row.addWidget(self.b_assign)
        v.addLayout(row)
        cl.addWidget(g)

        self.table = ParamTable()
        self.table.setMinimumHeight(230)
        cl.addWidget(self.table)

        grid = QGridLayout()
        self.b_auto = QPushButton("Auto-fit")
        self.b_auto.setToolTip("Global search, no starting values needed.")
        self.b_auto.setStyleSheet("font-weight: 600;")
        self.b_refine = QPushButton("Refine from table")
        self.b_boot = QPushButton("Bootstrap errors")
        self.n_boot = QSpinBox()
        self.n_boot.setRange(20, 1000)
        self.n_boot.setValue(100)
        self.b_rank = QPushButton("Suggest model")
        self.b_rank.setToolTip("Fits candidate circuits and ranks them by BIC.")
        self.b_apply = QPushButton("Fit selected from these values")
        self.b_apply.setToolTip("Refines every selected spectrum starting from the table.")
        grid.addWidget(self.b_auto, 0, 0)
        grid.addWidget(self.b_refine, 0, 1)
        grid.addWidget(self.b_boot, 1, 0)
        grid.addWidget(self.n_boot, 1, 1)
        grid.addWidget(self.b_rank, 2, 0)
        grid.addWidget(self.b_apply, 2, 1)
        self.b_mc = QPushButton("Monte-Carlo errors")
        self.b_mc.setToolTip("Refits synthetic spectra = fit + white noise at the level of the "
                             "residuals (the bootstrap resamples the real residuals instead).")
        self.b_infl = QPushButton("Parameter influence…")
        self.b_infl.setToolTip("Shows how much each parameter changes the spectrum.")
        grid.addWidget(self.b_mc, 3, 0)
        grid.addWidget(self.b_infl, 3, 1)
        self.b_circle = QPushButton("Circle tool")
        self.b_circle.setCheckable(True)
        self.b_circle.setToolTip("Click three points on an arc in the Nyquist plot; the circle "
                                 "gives R, n and C (or tau) of one block as starting values.")
        self.b_line = QPushButton("Line tool")
        self.b_line.setCheckable(True)
        self.b_line.setToolTip("Click two points along the low-frequency spur; its angle gives "
                               "the CPE exponent n and Q.")
        grid.addWidget(self.b_circle, 4, 0)
        grid.addWidget(self.b_line, 4, 1)
        self.preview = QCheckBox("Live preview of the table values")
        self.preview.setToolTip("Draws the model from the values in the table (green dashed) "
                                "while you edit them: a test fit without fitting.")
        self.preview.setChecked(True)
        grid.addWidget(self.preview, 5, 0, 1, 2)
        cl.addLayout(grid)
        row = QHBoxLayout()
        row.addWidget(QLabel("Models to compare"))
        self.cand = QComboBox()
        self.cand.addItem("Solid-electrolyte set")
        self.cand.addItems(CATEGORIES)
        self.cand.addItem("Whole library (slow)")
        row.addWidget(self.cand, 1)
        cl.addLayout(row)
        self.weight = QComboBox()
        self.weight.addItems(["modulus", "unit"])
        self.weight.setCurrentText(win.project.settings.get("weighting", "modulus"))
        row = QHBoxLayout()
        row.addWidget(QLabel("Weighting"))
        row.addWidget(self.weight)
        cl.addLayout(row)
        row = QHBoxLayout()
        self.loss = QComboBox()
        self.loss.addItems(["Ordinary least squares", "Robust (soft L1)", "Robust (Cauchy)"])
        self.loss.setToolTip("Robust losses down-weight points far off the curve (range-switch "
                             "glitches, mains pickup) instead of letting them pull the fit.")
        self.search = QComboBox()
        self.search.addItems(["Standard search", "Thorough (differential evolution)"])
        self.search.setToolTip("Auto-fit search. Thorough is slower; use it when the standard "
                               "auto-fit stops in a poor solution.")
        row.addWidget(self.loss)
        row.addWidget(self.search)
        cl.addLayout(row)
        self.report = QPlainTextEdit()
        self.report.setReadOnly(True)
        self.report.setMinimumHeight(170)
        cl.addWidget(self.report)
        cl.addWidget(QLabel("Model ranking and bootstrap"))
        self.notes = QPlainTextEdit()
        self.notes.setReadOnly(True)
        self.notes.setMinimumHeight(140)
        cl.addWidget(self.notes)

        g = QGroupBox("Reports and results files")
        v2 = QVBoxLayout(g)
        st = self.win.settings
        self.auto_rep = QCheckBox("Save a report after every fit / refinement")
        self.auto_rep.setChecked(st.value("report_auto", True, type=bool))
        self.auto_rep.toggled.connect(lambda on: st.setValue("report_auto", on))
        v2.addWidget(self.auto_rep)
        self.rep_csv = QCheckBox("Also save parameters and fitted data as CSV")
        self.rep_csv.setChecked(st.value("report_csv", True, type=bool))
        self.rep_csv.toggled.connect(lambda on: st.setValue("report_csv", on))
        v2.addWidget(self.rep_csv)
        self.rep_loc = QComboBox()
        self.rep_loc.addItems(["Next to the data (OpenEIS_results folder)", "One fixed folder"])
        self.rep_loc.setCurrentIndex(1 if st.value("report_location", "data") == "fixed" else 0)
        self.rep_loc.currentIndexChanged.connect(self._loc_changed)
        v2.addWidget(self.rep_loc)
        row = QHBoxLayout()
        self.rep_dir = QLineEdit(st.value("report_dir", ""))
        self.rep_dir.setPlaceholderText("fixed folder")
        self.rep_dir.editingFinished.connect(
            lambda: (st.setValue("report_dir", self.rep_dir.text()), self.update_dir_label()))
        self.b_dir = QPushButton("Folder…")
        self.b_dir.clicked.connect(self.choose_dir)
        row.addWidget(self.rep_dir, 1)
        row.addWidget(self.b_dir)
        v2.addLayout(row)
        self.allow_od = QCheckBox("Allow saving inside OneDrive folders")
        self.allow_od.setChecked(st.value("allow_onedrive", False, type=bool))
        self.allow_od.setToolTip("Off: when the data folder is synchronised by OneDrive, results "
                                 "go to <home>/OpenEIS_results instead.")
        self.allow_od.toggled.connect(lambda on: (st.setValue("allow_onedrive", on),
                                                  self.update_dir_label()))
        v2.addWidget(self.allow_od)
        self.dir_lab = QLabel()
        self.dir_lab.setWordWrap(True)
        self.dir_lab.setProperty("role", "hint")
        self.dir_lab.setTextInteractionFlags(Qt.TextSelectableByMouse)
        v2.addWidget(self.dir_lab)
        row = QHBoxLayout()
        b2 = QPushButton("Report for this spectrum now…")
        b2.clicked.connect(self.report_now)
        b3 = QPushButton("Open results folder")
        b3.clicked.connect(self.open_dir)
        row.addWidget(b2)
        row.addWidget(b3)
        v2.addLayout(row)
        cl.addWidget(g)
        self._loc_changed(self.rep_loc.currentIndex(), save=False)

        self.plot = PlotCanvas(self, (7, 6))
        sp = QSplitter()
        sp.addWidget(scroll(ctrl))
        sp.addWidget(self.plot)
        sp.setStretchFactor(1, 1)
        QVBoxLayout(self).addWidget(sp)
        self._sp, self.cards = sp, None

        self.b_auto.clicked.connect(lambda: self.run_fit(auto=True))
        self.b_refine.clicked.connect(lambda: self.run_fit(auto=False))
        self.b_boot.clicked.connect(self.run_bootstrap)
        self.b_rank.clicked.connect(self.run_rank)
        self.b_apply.clicked.connect(self.run_apply)
        self.b_mc.clicked.connect(self.run_montecarlo)
        self.b_infl.clicked.connect(self.show_influence)
        self.b_circle.toggled.connect(lambda on: self.set_shape("circle" if on else None))
        self.b_line.toggled.connect(lambda on: self.set_shape("line" if on else None))
        self.preview.toggled.connect(lambda _: self.refresh())
        from PySide6.QtCore import QTimer

        self._ptimer = QTimer(self)
        self._ptimer.setSingleShot(True)
        self._ptimer.setInterval(200)
        self._ptimer.timeout.connect(self.refresh)
        self.table.itemChanged.connect(lambda it: it.column() in (1, 4) and self._ptimer.start())
        self.shape = None
        self.shape_pts = []
        self._an = None
        self.plot.canvas.mpl_connect("button_press_event", self.on_plot_click)
        self.weight.currentTextChanged.connect(
            lambda t: self.win.project.settings.__setitem__("weighting", t))
        self.circuit = None
        self.circuit_changed()

    # ---------------------------------------------------------- model
    def fill_presets(self):
        """Presets drop-down: My circuits first, then the built-in presets."""
        from .. import user_lib

        self.preset.blockSignals(True)
        self.preset.clear()
        self.preset.addItem("Presets and my circuits…")
        mine = user_lib.circuits()
        if mine:
            self.preset.addItem("── My circuits ──")
            self.preset.model().item(self.preset.count() - 1).setEnabled(False)
            for e in sorted(mine, key=lambda e: e["name"]):
                self.preset.addItem("★ " + e["name"], e)
            self.preset.addItem("── Built-in ──")
            self.preset.model().item(self.preset.count() - 1).setEnabled(False)
        for k in PRESETS:
            self.preset.addItem(k, PRESETS[k])
        self.preset.blockSignals(False)

    def use_preset(self, i):
        d = self.preset.itemData(i) if i > 0 else None
        if isinstance(d, dict):
            self.use_my_circuit(d)
        elif isinstance(d, str):
            self.circ.setText(d)
            self.circuit_changed()
        self.preset.setCurrentIndex(0)

    def use_my_circuit(self, e):
        self.set_circuit_text(e["circuit"])
        if e.get("start") and self.circuit is not None:
            # saved names may use older numbering (R0, Ro …): map by position
            try:
                old = Circuit(e["circuit"]).param_names
            except CircuitError:
                old = []
            ren = dict(zip(old, self.circuit.param_names)) if len(old) == len(
                self.circuit.param_names) else {}
            self.table.apply_values({ren.get(k, k): v for k, v in e["start"].items()},
                                    {ren.get(k, k) for k in e.get("fixed", [])})
            self.refresh()
        self.win.log(f"My circuit: {e['name']}  ({e['circuit']})")

    def open_fit_window(self):
        from .circuit_tools import FitWindow

        if getattr(self, "_fitwin", None) is None:
            self._fitwin = FitWindow(self)
        self._fitwin.show()
        self._fitwin.raise_()
        self._fitwin.sync(force=True)

    def open_builder(self):
        from .circuit_tools import BuilderDialog

        dlg = BuilderDialog(self, "")
        if dlg.exec() and dlg.result:
            self.set_circuit_text(dlg.result)
            self.win.log(f"Built circuit {dlg.result}")

    def save_my_circuit(self):
        from .circuit_tools import SaveCircuitDialog

        if self.circuit is None:
            QMessageBox.information(self, "Save circuit", "Type a valid circuit first.")
            return
        vals = dict(zip(self.circuit.param_names, self.table.values()))
        dlg = SaveCircuitDialog(self, self.circuit.string, vals, self.table.fixed_names())
        if dlg.exec():
            self.fill_presets()
            self.win.log(f"Saved “{dlg.entry['name']}” to My circuits")

    def open_my_circuits(self):
        from .circuit_tools import MyCircuitsDialog

        dlg = MyCircuitsDialog(self)
        dlg.exec()
        self.fill_presets()
        if dlg.chosen is not None:
            self.use_my_circuit(dlg.chosen)

    def new_element(self):
        from .circuit_tools import ElementDialog

        dlg = ElementDialog(self)
        if dlg.exec():
            e = dlg.entry
            self.win.log(f"New element {e['kind']} ({', '.join(e['params'])}); "
                         f"use it as {e['kind']}1 in a circuit")

    def _loc_changed(self, i, save=True):
        if save:
            self.win.settings.setValue("report_location", "fixed" if i == 1 else "data")
        self.rep_dir.setEnabled(i == 1)
        self.b_dir.setEnabled(i == 1)
        self.update_dir_label()

    def update_dir_label(self):
        if hasattr(self, "dir_lab"):
            s = self.win.current() if hasattr(self.win, "list") else None
            self.dir_lab.setText(f"Results for {s.name if s else 'this project'} go to: "
                                 f"{self.win.report_dir()}")

    def choose_dir(self):
        from ..output import onedrive_root

        d = QFileDialog.getExistingDirectory(self, "Results folder", self.rep_dir.text())
        if not d:
            return
        if onedrive_root(d) and not self.allow_od.isChecked():
            QMessageBox.warning(self, "Results folder",
                                f"{d} is synchronised by OneDrive. Results will be saved in "
                                "<home>/OpenEIS_results instead unless you tick 'Allow saving "
                                "inside OneDrive folders'.")
        self.rep_dir.setText(d)
        self.win.settings.setValue("report_dir", d)
        self.update_dir_label()

    def open_dir(self):
        from PySide6.QtCore import QUrl
        from PySide6.QtGui import QDesktopServices

        s = self.win.current()
        d = self.win.output_dir([s] if s else [])
        d.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(d)))

    def report_now(self):
        s = self.win.current()
        r = self._result(s)
        if r is None:
            QMessageBox.information(self, "Report", "Fit the spectrum first.")
            return
        folder = self.win.output_dir([s])
        folder.mkdir(parents=True, exist_ok=True)
        default = str(folder / self.win.report_name(s.name, r.method))
        path, _ = QFileDialog.getSaveFileName(self, "Save report", default, "PDF (*.pdf)")
        if path:
            self.win.make_reports({s.name: r}, explicit_paths={s.name: path})

    def open_library(self):
        from .library_dialog import LibraryDialog

        dlg = LibraryDialog(self)
        if dlg.exec() and dlg.chosen is not None:
            self.set_circuit_text(dlg.chosen.circuit)
            self.win.log(f"Model: {dlg.chosen.name}  ({dlg.chosen.circuit})")

    def circuit_changed(self):
        from ..circuits import renumber
        try:
            # EC-Lab numbering: R1, R2 … and Q1, Q2 … in order of appearance
            c = Circuit(renumber(self.circ.text()))
        except CircuitError as exc:
            self.circ_err.setText(str(exc))
            return
        self.circ_err.setText("")
        if self.circ.text().replace(" ", "") != c.paper:
            self.circ.blockSignals(True)
            self.circ.setText(c.paper)          # always shown the way papers write it
            self.circ.blockSignals(False)
        self.circuit = c
        self.win.project.settings["circuit"] = c.string
        s = self.win.current() if hasattr(self.win, "list") else None
        if s is not None and not getattr(self, "_following", False):
            self.win.project.assign_model([s.name], c.string)
            self.win.refresh_list() if hasattr(self.win, "refresh_list") else None
        self.refresh()

    def set_circuit_text(self, text):
        self.circ.setText(text)
        self.circuit_changed()

    def follow_spectrum(self, s):
        """Show the circuit assigned to spectrum s (each spectrum has its own model)."""
        if s is None:
            return
        m = self.win.project.model_of(s.name)
        if m and (self.circuit is None or m != self.circuit.string):
            self._following = True
            try:
                self.set_circuit_text(m)
            finally:
                self._following = False

    def assign_selected(self):
        if self.circuit is None:
            return
        sel = self.win.selected()
        self.win.project.assign_model([x.name for x in sel], self.circuit.string)
        self.win.log(f"{self.circuit.string} assigned to {len(sel)} spectra")
        self.win.data_changed()

    # ---------------------------------------------------------- shape tools
    def set_shape(self, mode):
        for b, m in ((self.b_circle, "circle"), (self.b_line, "line")):
            if m != mode and b.isChecked():
                b.blockSignals(True)
                b.setChecked(False)
                b.blockSignals(False)
        self.shape = mode
        self.shape_pts = []
        if mode:
            self.win.statusBar().showMessage(
                "Circle tool: click three points on one arc" if mode == "circle" else
                "Line tool: click two points along the spur", 15000)
        self.refresh()

    def on_plot_click(self, ev):
        if not self.shape or ev.inaxes is None or ev.inaxes is not self._an or ev.button != 1:
            return
        if nav_active(self.plot.toolbar):
            return
        self.shape_pts.append((ev.xdata, ev.ydata))
        ev.inaxes.plot([ev.xdata], [ev.ydata], "+", ms=12, mew=2, color=P.RED)
        self.plot.draw()
        need = 3 if self.shape == "circle" else 2
        if len(self.shape_pts) >= need:
            pts, mode = self.shape_pts[:need], self.shape
            self.shape_pts = []
            self.apply_shape(mode, pts)

    def apply_shape(self, mode, pts):
        from PySide6.QtWidgets import QInputDialog

        from ..shapes import arc_estimate, block_parameters, line_estimate

        s = self.win.current()
        c = self.circuit
        if s is None or c is None:
            return
        a = s.active()
        try:
            est = arc_estimate(pts, a.f, a.Z) if mode == "circle" else line_estimate(pts, a.f, a.Z)
        except ValueError as exc:
            QMessageBox.information(self, "Shape tool", str(exc))
            return
        if mode == "circle":
            blocks = list(c.rc_pairs(np.ones(c.n_params)).keys())
            if not blocks:
                QMessageBox.information(self, "Circle tool", "The circuit has no RC block "
                                        "(p(R,C), p(R,CPE), Zarc, K, HN …).")
                return
            msg = (f"R = {est['R']:.4g} Ω, n = {est['n']:.3f}, f_top = {est['f_apex']:.4g} Hz, "
                   f"C = {sci(est['C'], 4)} F\n\nUse for which block?")
            lab, ok = QInputDialog.getItem(self, "Circle tool", msg, blocks, 0, False)
            if not ok:
                return
            vals = block_parameters(c, lab, est)
            if "R0" in c.param_names and est["R_offset"] > 0:
                cur = self.table.values()[c.param_names.index("R0")]
                if cur is None:
                    vals["R0"] = est["R_offset"]
        else:
            cpes = [e.label for e in c.elements if e.kind == "CPE"]
            if not cpes:
                QMessageBox.information(self, "Line tool", "The circuit has no CPE.")
                return
            msg = (f"angle {est['angle_deg']:.1f}°, n = {est['n']:.3f}, Q = {sci(est['Q'], 4)}\n\n"
                   "Use for which CPE?")
            lab, ok = QInputDialog.getItem(self, "Line tool", msg, cpes, len(cpes) - 1, False)
            if not ok:
                return
            vals = {f"{lab}_n": est["n"], f"{lab}_Q": est["Q"]}
        self.table.blockSignals(True)
        for name, v in vals.items():
            if name in c.param_names and np.isfinite(v):
                self.table.item(c.param_names.index(name), 1).setText(fmt(float(v), 5))
        self.table.blockSignals(False)
        self.win.log("Starting values from the " + mode + " tool: " +
                     ", ".join(f"{k} = {v:.4g}" for k, v in vals.items()))
        self._shape_overlay = (mode, est, pts)
        self.refresh()

    def save_circuit_image(self):
        from matplotlib.figure import Figure

        from ..output import safe_stem

        if self.circuit is None:
            return
        s = self.win.current()
        r = self._result(s)
        folder = self.win.output_dir([s] if s else [])
        folder.mkdir(parents=True, exist_ok=True)
        path, _ = QFileDialog.getSaveFileName(
            self, "Save circuit image",
            str(folder / f"circuit_{safe_stem(s.name) if s else 'model'}.png"),
            "PNG (*.png);;SVG (*.svg);;PDF (*.pdf)")
        if not path:
            return
        with P.theme("light"):
            fig = Figure(figsize=(max(4, 0.9 * len(self.circuit.elements) + 2), 2.2))
            ax = fig.add_subplot(111)
            draw_circuit(ax, self.circuit, r.params if r is not None else None)
            fig.savefig(path, dpi=300, bbox_inches="tight")
        self.win.log(f"Saved {path}")

    def run_montecarlo(self):
        from ..analysis import monte_carlo

        s = self.win.current()
        r = self._result(s)
        if r is None:
            QMessageBox.information(self, "Monte Carlo", "Fit the spectrum first.")
            return
        n = self.n_boot.value()

        def done(b):
            lines = [f"Monte Carlo ({len(b['samples'])} refits, noise {100 * b['noise']:.3f} % "
                     "per component), 95 % interval:"]
            for name, v, sd, lo, hi in zip(r.circuit.param_names, r.params, b["std"],
                                           b["p2.5"], b["p97.5"]):
                lines.append(f"  {name:<10} {v:.4g} ± {100 * sd / v:.2f} %  [{lo:.4g}, {hi:.4g}]")
            self.notes.appendPlainText(f"\n{s.name}\n" + "\n".join(lines))
            self.win.bootstraps[s.name] = (r, b)
            self.win.log(f"{s.name}: Monte-Carlo errors done (included in the next PDF report)")

        self.win.run_task(lambda progress: monte_carlo(r, n=n, progress=progress), done,
                          "Monte Carlo")

    def show_influence(self):
        from .dialogs import InfluenceDialog

        s = self.win.current()
        r = self._result(s)
        if r is None:
            vals = self.table.values() if self.circuit else []
            if s is None or not vals or any(v is None for v in vals):
                QMessageBox.information(self, "Parameter influence",
                                        "Fit the spectrum or fill every value in the table.")
                return
            from ..fitting import FitResult

            a = s.active()
            r = FitResult(self.circuit, np.array(vals, float), np.zeros(len(vals)), a.f, a.Z,
                          0.0, "modulus", True, "table values")
        InfluenceDialog(self, r, s.name).exec()

    def _result(self, s):
        r = self.win.project.fits.get(s.name) if s else None
        return r if (r is not None and self.circuit is not None
                     and r.circuit.string == self.circuit.string) else None

    # ---------------------------------------------------------- actions
    def _inputs(self, s):
        a = s.active()
        return a, self.table.fixed(), self.table.resolved_bounds(a.Z), self.weight.currentText()

    def fit_options(self):
        """Loss and search chosen in the panel, as fit() keyword arguments."""
        loss = ["linear", "soft_l1", "cauchy"][self.loss.currentIndex()]
        search = ["multistart", "de"][self.search.currentIndex()]
        return {"loss": loss, "search": search}

    def run_fit(self, auto):
        s = self.win.current()
        if s is None or self.circuit is None:
            return
        try:
            a, fixed, bounds, w = self._inputs(s)
            p0 = None
            if not auto:
                vals = self.table.values()
                if any(v is None for v in vals):
                    raise ValueError("Every parameter needs a value to refine; use Auto-fit.")
                p0 = np.clip(vals, [b[0] for b in bounds], [b[1] for b in bounds])
        except ValueError as exc:
            QMessageBox.warning(self, "Fit", str(exc))
            return
        circ = self.circuit
        opts = self.fit_options()

        def job():
            return fit(circ, a.f, a.Z, p0=p0, bounds=bounds, weighting=w, fixed=fixed,
                       **opts)

        def done(r):
            self.win.log(f"{s.name}: {'auto-fit' if auto else 'refined'}, χ² = {sci(r.chi2, 4)}")
            self.win.record_fits({s.name: r}, "auto-fit" if auto else "refine")

        self.win.run_task(job, done, "Fitting " + s.name)

    def run_bootstrap(self):
        s = self.win.current()
        r = self._result(s)
        if r is None:
            QMessageBox.information(self, "Bootstrap", "Fit the spectrum first.")
            return
        n = self.n_boot.value()

        def done(b):
            lines = [f"Bootstrap ({len(b['samples'])} refits), 95 % interval:"]
            for name, v, sd, lo, hi in zip(r.circuit.param_names, r.params, b["std"],
                                           b["p2.5"], b["p97.5"]):
                lines.append(f"  {name:<10} {v:.4g} ± {100 * sd / v:.2f} %  [{lo:.4g}, {hi:.4g}]")
            self.notes.appendPlainText(f"\n{s.name}\n" + "\n".join(lines))
            self.win.bootstraps[s.name] = (r, b)
            self.win.log(f"{s.name}: bootstrap done (included in the next PDF report)")

        self.win.run_task(lambda progress: bootstrap(r, n=n, progress=progress), done,
                          "Bootstrap")

    def run_rank(self):
        s = self.win.current()
        if s is None:
            return
        a = s.active()
        choice = self.cand.currentText()
        if choice == "Solid-electrolyte set":
            base = CANDIDATES
        elif choice.startswith("Whole library"):
            base = [m.circuit for m in MODELS]
        else:
            base = [m.circuit for m in MODELS if m.category == choice]
        cands = list(dict.fromkeys(base + ([self.circuit.string] if self.circuit else [])))
        w = self.weight.currentText()

        def done(out):
            df, fits = out
            lines = ["Model ranking: supported models first (all parameters determined), "
                     "then BIC (ΔBIC > 10 is decisive).",
                     "  ✓ = supported   ✗ = a parameter at a bound or error > 50 %"]
            for _, row in df.iterrows():
                if pd.isna(row.get("BIC", np.nan)):
                    continue
                mark = "✓" if row["supported"] else "✗"
                extra = f"  at bound: {row['at bound']}" if row["at bound"] else ""
                lines.append(f"  {mark} ΔBIC {row['ΔBIC']:8.1f}   k={int(row['k']):<2}  max err "
                             f"{row['max err %']:8.1f} %   {row['circuit']}{extra}")
            self.notes.setPlainText(f"{s.name}\n" + "\n".join(lines))
            best = df.circuit.iloc[0]
            self.set_circuit_text(best)
            self.win.log(f"{s.name}: best model by BIC is {best}")
            self.win.record_fits({s.name: fits[best]}, "model ranking")

        opts = self.fit_options()
        self.win.run_task(lambda progress: rank_models(a.f, a.Z, cands, w, progress=progress,
                                                       loss=opts["loss"]),
                          done, "Ranking models")

    def run_apply(self):
        sel = self.win.selected()
        if not sel or self.circuit is None:
            return
        vals = self.table.values()
        if any(v is None for v in vals):
            QMessageBox.information(self, "Fit selected", "Fill every value first (fit one "
                                    "spectrum, then use its values for the rest).")
            return
        circ, w = self.circuit, self.weight.currentText()
        fixed = self.table.fixed()
        opts = self.fit_options()

        def job(progress):
            out = {}
            for i, s in enumerate(sel):
                a = s.active()
                out[s.name] = fit(circ, a.f, a.Z, p0=vals, weighting=w, fixed=fixed,
                                  loss=opts["loss"])
                progress(i + 1, len(sel))
            return out

        def done(out):
            self.win.log(f"Refitted {len(out)} spectra from the table values")
            self.win.record_fits(out, "refine (batch)")

        self.win.run_task(job, done, "Fitting selected")

    # ---------------------------------------------------------- display
    def refresh(self):
        self.update_dir_label()
        s = self.win.current()
        self.follow_spectrum(s)
        if self.circuit is None:
            return
        r = self._result(s)
        draw_circuit(self.schem.fig.add_subplot(111) if not self.schem.fig.axes
                     else self.schem.fig.axes[0], self.circuit)
        self.schem.draw()
        self.table.set_circuit(self.circuit, s.active().Z if s and s.n_active else None, r)
        fig = self.plot.fig
        fig.clear()
        if s is None:
            self.plot.message("No spectrum selected.")
            return
        view = self.view.currentText() if getattr(self, "view", None) is not None else "All"
        if self.shape:
            view = "All" if view == "All" else "Nyquist"
        if view == "All":
            gs = fig.add_gridspec(3, 2, height_ratios=[1.4, 0.8, 0.8])
            an = fig.add_subplot(gs[0, :])
            am = fig.add_subplot(gs[1, 0])
            ap = fig.add_subplot(gs[2, 0], sharex=am)
            ar = fig.add_subplot(gs[1:, 1])
        else:
            # one plot fills the canvas; the others are drawn on a scratch figure
            from matplotlib.figure import Figure as _F
            junk = _F()
            an, am, ar = (junk.add_subplot(311), junk.add_subplot(312), junk.add_subplot(313))
            if view == "Nyquist":
                an = fig.add_subplot(111)
            elif view == "Bode":
                gs = fig.add_gridspec(2, 1)
                am = fig.add_subplot(gs[0])
                ap = fig.add_subplot(gs[1], sharex=am)
            else:
                ar = fig.add_subplot(111)
            if view != "Bode":
                ap = junk.add_subplot(111)
        m = s.mask
        an.plot(s.Z.real[m], -s.Z.imag[m], color=P.BLUE, mfc=P.BLUE, label="data", **active_kw())
        if (~m).any():
            an.plot(s.Z.real[~m], -s.Z.imag[~m], label="masked", **masked_kw())
        am.loglog(s.f[m], np.abs(s.Z[m]), color=P.BLUE, mfc=P.BLUE, **active_kw())
        ap.semilogx(s.f[m], -np.angle(s.Z[m], deg=True), color=P.BLUE, mfc=P.BLUE, **active_kw())
        if r is not None:
            ff = np.logspace(np.log10(s.f.max()), np.log10(s.f.min()), 400)
            zf = r.circuit.impedance(r.params, ff)
            an.plot(zf.real, -zf.imag, "-", lw=P.GRAPH["line_width"], color=P.ORANGE, label="fit")
            am.loglog(ff, np.abs(zf), "-", lw=P.GRAPH["line_width"], color=P.ORANGE)
            ap.semilogx(ff, -np.angle(zf, deg=True), "-", lw=P.GRAPH["line_width"], color=P.ORANGE)
            rr, ri = r.residuals()
            P.residual_plot(ar, r.f, rr, ri, f"Residuals, χ² = {sci(r.chi2, 3)}")
            self.report.setPlainText(self._summary(s, r))
        else:
            ar.axis("off")
            self.report.setPlainText("Not fitted with this circuit yet. Click Auto-fit.")
        vals = self.table.values()
        if self.preview.isChecked() and vals and all(v is not None for v in vals) and (
                r is None or not np.allclose(vals, r.params, rtol=1e-4)):
            try:
                ff = np.logspace(np.log10(s.f.max()), np.log10(s.f.min()), 300)
                zp = self.circuit.impedance(vals, ff)
                an.plot(zp.real, -zp.imag, "--", lw=1.5, color=P.GREEN, label="table values")
                am.loglog(ff, np.abs(zp), "--", lw=1.2, color=P.GREEN)
                ap.semilogx(ff, -np.angle(zp, deg=True), "--", lw=1.2, color=P.GREEN)
            except Exception:  # noqa: BLE001
                pass
        an.set_xlabel("Z′ / Ω")
        an.set_ylabel("−Z″ / Ω")
        zoom_to_arcs(an, s.Z[m] if m.any() else s.Z)
        ov = getattr(self, "_shape_overlay", None)
        if ov is not None:
            mode, est, pts = ov
            if mode == "circle":
                from matplotlib.patches import Circle

                xc, yc, rad = est["circle"]
                an.add_patch(Circle((xc, yc), rad, fill=False, ls=":", lw=1.4, ec=P.RED))
            else:
                (x1, y1), (x2, y2) = pts
                an.plot([x1, x2], [y1, y2], ":", lw=1.6, color=P.RED)
            self._shape_overlay = None
        for (x, y) in self.shape_pts:
            an.plot([x], [y], "+", ms=12, mew=2, color=P.RED)
        if self.shape:
            an.set_title(("Circle tool: click 3 points on one arc" if self.shape == "circle"
                          else "Line tool: click 2 points on the spur")
                         + f"  ({len(self.shape_pts)} so far)", loc="left", fontsize=9,
                         color=P.RED)
        self._an = an
        an.legend(fontsize=8)
        if not self.shape:
            an.set_title(s.name, loc="left", fontsize=10)
        am.set_ylabel("|Z| / Ω")
        ap.set_ylabel("−phase / °")
        ap.set_xlabel("f / Hz")
        if view == "Bode":
            am.set_title(s.name, loc="left", fontsize=10)
        elif view == "Residuals" and r is None:
            ar.axis("on")
            ar.text(0.5, 0.5, "Fit the spectrum to see residuals", ha="center",
                    va="center", transform=ar.transAxes)
        self.plot.draw()
        if getattr(self, "cards", None):
            self._update_cards(s, r)

    def enable_cards(self):
        """Modern layout: fit result cards and a plot selector above the plot."""
        from .modern import card

        box = QWidget()
        v = QVBoxLayout(box)
        v.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        row.setSpacing(10)
        self.c_chi = card("Reduced χ²", "—", icon_name="autofit")
        self.c_sig = card("Total σ / S cm⁻¹", "—", icon_name="arrhenius")
        self.c_cap = card("Relaxations (C_eff)", "—", icon_name="circuit")
        self.pill_fit = QLabel("")
        self.pill_fit.setObjectName("Pill")
        self.c_chi.layout().itemAt(0).layout().insertWidget(1, self.pill_fit)
        for c in (self.c_chi, self.c_sig, self.c_cap):
            row.addWidget(c, 1)
        v.addLayout(row)
        v.addSpacing(6)
        bar = QHBoxLayout()
        bar.addWidget(QLabel("Plot"))
        self.view = QComboBox()
        self.view.addItems(["Nyquist", "Bode", "Residuals", "All"])
        self.view.setMinimumWidth(120)
        self.view.currentIndexChanged.connect(lambda _: self.refresh())
        bar.addWidget(self.view)
        bar.addStretch(1)
        b_win = QPushButton("⧉ Fit window")
        b_win.setToolTip("Open the circuit, parameter table and fit buttons in a separate "
                         "window you can move anywhere (like EC-Lab Z Fit); the plot gets the "
                         "whole page")
        b_win.clicked.connect(self.open_fit_window)
        bar.addWidget(b_win)
        b_tex = QPushButton("Copy LaTeX table")
        b_tex.setToolTip("Fitted values ± errors as a LaTeX table (booktabs), with "
                         "R₁, Q₁, n₁ … symbols. Also saved as .tex next to each fit report.")
        b_tex.clicked.connect(self.copy_latex)
        bar.addWidget(b_tex)
        self.b_auto.setObjectName("Dark")
        v.addLayout(bar)
        v.addWidget(self.plot, 1)
        self._sp.addWidget(box)
        self._sp.setStretchFactor(1, 1)
        self._sp.setSizes([430, 850])
        self.cards = True
        self.refresh()

    def copy_latex(self):
        from PySide6.QtWidgets import QApplication

        from ..latex import fit_table
        s = self.win.current()
        r = self._result(s) if s is not None else None
        if r is None:
            QMessageBox.information(self, "LaTeX table", "Fit the spectrum first.")
            return
        pr = self.win.project
        QApplication.clipboard().setText(fit_table(s.name, r, pr.thickness_cm, pr.area_cm2,
                                                   s.T_C))
        self.win.log(f"LaTeX table for {s.name} copied to the clipboard")

    def _update_cards(self, s, r):
        if r is None:
            for c in (self.c_chi, self.c_sig, self.c_cap):
                c.value.setText("—")
            self.c_cap.caption.setText("Relaxations (C_eff)")
            self.pill_fit.setText("not fitted")
            self.pill_fit.setProperty("kind", "none")
        else:
            pr = self.win.project
            self.c_chi.value.setText(f"{sci(r.chi2, 3)}")
            names = list(r.circuit.param_names)
            # n = 1 at its upper bound is a real result (ideal capacitor), not a failure
            ideal = [b for b in r.at_bound if b.endswith("_n")
                     and r.params[names.index(b)] >= 0.999]
            bad = bool(set(r.at_bound) - set(ideal)) or any(
                n not in r.fixed and np.isfinite(e) and e > 50 for n, e in r.rel_err.items())
            self.pill_fit.setText("check" if bad else "✓ fitted")
            self.c_chi.caption.setText("Reduced χ²" + (" · n = 1: ideal C" if ideal and not bad else ""))
            self.pill_fit.setProperty("kind", "fail" if bad else "fit")
            pairs = r.circuit.rc_pairs(r.params) or {}
            # total resistance up to the electrode response: series R0 + every RC arc
            names = list(r.circuit.param_names)
            Rtot = sum(d["R"] for d in pairs.values())
            if "R0" in names:
                Rtot += float(r.params[names.index("R0")])
            if Rtot > 0:
                self.c_sig.value.setText(f"{sci(pr.thickness_cm / (Rtot * pr.area_cm2), 4)}")
                self.c_sig.caption.setText(f"Total σ / S cm⁻¹ · R = {Rtot:.4g} Ω")
            else:
                self.c_sig.value.setText("—")
            if pairs:
                self.c_cap.value.setText(" · ".join(f"{sci(d['C_eff'], 2)}" for d in pairs.values()))
                from ..circuits import pretty_label
                self.c_cap.caption.setText("C_eff / F: " + ", ".join(pretty_label(k) for k in pairs))
            else:
                self.c_cap.value.setText("—")
        self.pill_fit.style().polish(self.pill_fit)

    def _summary(self, s, r):
        pr = self.win.project
        ic = information_criteria(r)
        from ..library import find

        lib = find(r.circuit.string)
        from ..circuits import pretty_label, pretty_param
        lines = [f"{s.name}   T = {s.T_C if s.T_C is not None else '?'} °C",
                 f"Circuit: {r.circuit.paper}",
                 f"Model: {lib.name}" if lib else "",
                 f"χ² (reduced) = {sci(r.chi2, 4)}   AIC = {ic['AIC']:.1f}   BIC = {ic['BIC']:.1f}",
                 r.message if r.message.startswith("global") else "", ""]
        pairs = r.circuit.rc_pairs(r.params)
        if pairs:
            lines.append("Relaxations (C_eff: bulk ~1e-12–1e-11 F, GB ~1e-11–1e-8 F, "
                         "electrode ~1e-7–1e-5 F)")
            for lab, d in pairs.items():
                sig = pr.thickness_cm / (d["R"] * pr.area_cm2)
                lines.append(f"  {pretty_label(lab):<7} R = {d['R']:.4g} Ω   C_eff = {sci(d['C_eff'], 4)} F   "
                             f"f = {sci(d['f_peak'], 4)} Hz   σ = {sci(sig, 4)} S/cm")
        bad = [n for n, e in r.rel_err.items()
               if n not in r.fixed and n not in r.at_bound and np.isfinite(e) and e > 50]
        if r.at_bound:
            lines += ["", "Stopped at a bound (not determined): "
                      + ", ".join(pretty_param(n) for n in r.at_bound),
                      "Usually the element is not needed (e.g. R0 → 0) or the bound is too "
                      "narrow: remove the element, fix it, or widen its Min/Max."]
        if bad:
            lines += ["", "Poorly determined (error > 50 %): "
                      + ", ".join(pretty_param(n) for n in bad),
                      "The spectrum may not contain that feature, or the circuit has more "
                      "elements than the data support."]
        return "\n".join(x for x in lines if x is not None)


# ======================================================================= DRT

class DRTPanel(Panel):
    LAMS = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]

    def __init__(self, win):
        super().__init__(win)
        ctrl = QWidget()
        cl = QVBoxLayout(ctrl)
        g = QGroupBox("Settings")
        f = QFormLayout(g)
        self.lam = QLineEdit("1e-2")
        self.b_auto = QPushButton("Auto λ")
        self.b_auto.setToolTip("Discrepancy principle: the smoothest DRT that still fits "
                               "the data to within the Lin-KK noise level.")
        row = QHBoxLayout()
        row.addWidget(self.lam)
        row.addWidget(self.b_auto)
        f.addRow("λ", row)
        self.ppd = QSpinBox()
        self.ppd.setRange(5, 40)
        self.ppd.setValue(10)
        f.addRow("Points / decade", self.ppd)
        self.order = QComboBox()
        self.order.addItems(["2nd derivative", "1st derivative", "ridge (0th)"])
        f.addRow("Penalty", self.order)
        self.incc = QCheckBox("Series capacitor")
        f.addRow(self.incc)
        self.prom = QDoubleSpinBox()
        self.prom.setRange(0.01, 0.5)
        self.prom.setSingleStep(0.01)
        self.prom.setValue(0.05)
        f.addRow("Peak prominence", self.prom)
        cl.addWidget(g)
        g = QGroupBox("Subtract fitted elements first")
        v = QVBoxLayout(g)
        self.subs = QListWidget()
        self.subs.setMaximumHeight(110)
        v.addWidget(self.subs)
        v.addWidget(hint("Remove the blocking-electrode CPE so its spur does not create "
                         "false slow peaks. Needs a fit of this spectrum."))
        cl.addWidget(g)
        self.sweep = QCheckBox("Show λ sweep")
        self.overlay = QCheckBox("Overlay all selected spectra")
        cl.addWidget(self.sweep)
        cl.addWidget(self.overlay)
        self.peaks = QTableWidget(0, 5)
        self.peaks.setHorizontalHeaderLabels(["f / Hz", "τ / s", "R / Ω", "C_eff / F", "σ / S cm⁻¹"])
        self.peaks.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.peaks.verticalHeader().setVisible(False)
        self.peaks.setMinimumHeight(150)
        cl.addWidget(self.peaks)
        b = QPushButton("Export DRT (CSV)")
        b.clicked.connect(self.export)
        cl.addWidget(b)
        self.status = hint("")
        cl.addWidget(self.status)
        cl.addStretch()
        self.plot = PlotCanvas(self, (7, 6))
        sp = QSplitter()
        sp.addWidget(scroll(ctrl))
        sp.addWidget(self.plot)
        sp.setStretchFactor(1, 1)
        QVBoxLayout(self).addWidget(sp)
        self._sp, self.cards = sp, None
        self.lam.editingFinished.connect(self.refresh)
        for w in (self.ppd, self.prom):
            w.valueChanged.connect(self.refresh)
        self.order.currentIndexChanged.connect(self.refresh)
        for w in (self.incc, self.sweep, self.overlay):
            w.toggled.connect(self.refresh)
        self.subs.itemChanged.connect(self.refresh)
        self.b_auto.clicked.connect(self.auto_lambda)
        self._last = None
        self._sub_for = None

    def _settings(self):
        lam = parse_float(self.lam.text()) or 1e-2
        return dict(lam=lam, points_per_decade=self.ppd.value(),
                    order=[2, 1, 0][self.order.currentIndex()], include_C=self.incc.isChecked(),
                    peak_prominence=self.prom.value())

    def _update_subs(self, s):
        r = self.win.project.fits.get(s.name) if s else None
        key = (s.name if s else None, r.circuit.string if r else None)
        if key == self._sub_for:
            return
        self._sub_for = key
        self.subs.blockSignals(True)
        self.subs.clear()
        if r is not None:
            labs = [e.label for e in r.circuit.elements if e.kind in ("CPE", "C", "W", "Wo", "Ws", "TLM")]
            for i, lab in enumerate(labs):
                it = QListWidgetItem(lab)
                it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
                last_cpe = (i == len(labs) - 1 and lab.startswith("CPE")
                            and r.circuit.elements[-1].label == lab)
                it.setCheckState(Qt.Checked if last_cpe else Qt.Unchecked)
                self.subs.addItem(it)
        self.subs.blockSignals(False)

    def _data(self, s):
        """(f, Z_used, weight_Z, note) for one spectrum."""
        a = s.active()
        r = self.win.project.fits.get(s.name)
        labs = [self.subs.item(i).text() for i in range(self.subs.count())
                if self.subs.item(i).checkState() == Qt.Checked]
        if r is not None and labs and r.f.size == a.f.size and np.allclose(r.f, a.f):
            labs = [l for l in labs if any(e.label == l for e in r.circuit.elements)]
            if labs:
                return a.f, r.subtracted(labs), a.Z, "minus " + ", ".join(labs)
        return a.f, a.Z, None, "raw data"

    def auto_lambda(self):
        s = self.win.current()
        if s is None:
            return
        f, Z, wz, _ = self._data(s)
        st = self._settings()
        st.pop("lam")
        st.pop("peak_prominence")

        def done(out):
            lam, lams, rms = out
            self.lam.setText(f"{sci(lam, 1)}")
            self.win.log(f"{s.name}: automatic λ = {sci(lam, 1)}")
            self.refresh()

        self.win.run_task(lambda: select_lambda(f, Z, weight_Z=wz, **st), done, "Choosing λ")

    def refresh(self):
        s = self.win.current()
        fig = self.plot.fig
        fig.clear()
        if s is None or s.n_active < 8:
            self.plot.message("Select a spectrum with at least 8 active points.")
            return
        self._update_subs(s)
        st = self._settings()
        f, Z, wz, note = self._data(s)
        try:
            d = compute_drt(f, Z, weight_Z=wz, **st)
        except Exception as exc:  # noqa: BLE001
            self.plot.message(f"DRT failed: {exc}")
            return
        self._last = (s, d)
        view = self.view.currentText() if getattr(self, "view", None) is not None else "Both"
        if view == "Both":
            gs = fig.add_gridspec(2, 1, height_ratios=[1.5, 1])
            ax = fig.add_subplot(gs[0])
            ar = fig.add_subplot(gs[1])
        else:
            from matplotlib.figure import Figure as _F
            junk = _F()
            ax, ar = junk.add_subplot(211), junk.add_subplot(212)
            if view == "DRT":
                ax = fig.add_subplot(111)
            else:
                ar = fig.add_subplot(111)
                ar.set_title(s.name, loc="left", fontsize=10)
        if self.overlay.isChecked() and len(self.win.selected()) > 1:
            sel = self.win.selected()
            temps = [x.T_C for x in sel if x.T_C is not None]
            tmin, tmax = (min(temps), max(temps)) if temps else (0, 1)
            for k, sp in enumerate(sel):
                if sp.n_active < 8:
                    continue
                f2, Z2, w2, _ = self._data(sp)
                d2 = compute_drt(f2, Z2, weight_Z=w2, **st)
                frac = ((sp.T_C - tmin) / (tmax - tmin) if sp.T_C is not None and tmax > tmin
                        else k / max(len(sel) - 1, 1))
                lab = f"{sp.T_C:g} °C" if sp.T_C is not None else sp.name
                ax.semilogx(1 / (2 * np.pi * d2.tau), d2.gamma, lw=1.6, color=P.SEQ(frac), label=lab)
            ax.invert_xaxis()
            ax.set_xlabel("f / Hz")
            ax.set_ylabel("γ / Ω")
            ax.legend(fontsize=7, ncol=2)
        elif self.sweep.isChecked():
            for k, lam in enumerate(self.LAMS[1:-1]):
                st2 = dict(st, lam=lam)
                d2 = compute_drt(f, Z, weight_Z=wz, **st2)
                ax.semilogx(1 / (2 * np.pi * d2.tau), d2.gamma, lw=1.5,
                            color=P.SEQ(k / (len(self.LAMS) - 3)), label=f"λ = {sci(lam, 1)}")
            ax.invert_xaxis()
            ax.set_xlabel("f / Hz")
            ax.set_ylabel("γ / Ω")
            ax.legend(fontsize=8)
        else:
            P.drt_plot(ax, d)
        ax.set_title(f"{s.name}  ({note}, λ = {sci(st['lam'], 1)})", loc="left", fontsize=10)
        rr, ri = d.residuals()
        P.residual_plot(ar, f, rr, ri, "Reconstruction residuals")
        self.plot.draw()
        pr = self.win.project
        self.peaks.setRowCount(len(d.peaks))
        for i, p in enumerate(d.peaks):
            sig = pr.thickness_cm / (p.R * pr.area_cm2) if p.R > 0 else np.nan
            for j, v in enumerate([p.f, p.tau, p.R, p.C_eff, sig]):
                self.peaks.setItem(i, j, readonly_item(fmt(v), True))
        self.status.setText(f"R∞ = {d.R_inf:.4g} Ω, R_pol = {d.R_pol:.4g} Ω. Keep only peaks "
                            "that stay put over a decade of λ.")
        if getattr(self, "cards", None):
            self.c_rinf.value.setText(f"{d.R_inf:.4g} Ω")
            self.c_rpol.value.setText(f"{d.R_pol:.4g} Ω")
            self.c_peaks.value.setText(str(len(d.peaks)))
            self.c_peaks.caption.setText(f"Peaks · λ = {sci(st['lam'], 1)}")

    def enable_cards(self):
        """Modern layout: R∞ / R_pol / peak cards and a plot selector above the plot."""
        from .modern import card

        box = QWidget()
        v = QVBoxLayout(box)
        v.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        row.setSpacing(10)
        self.c_rinf = card("R∞ (high-frequency limit)", "—", icon_name="drt")
        self.c_rpol = card("R_pol (area under γ)", "—", icon_name="drt")
        self.c_peaks = card("Peaks", "—", icon_name="drt")
        for c in (self.c_rinf, self.c_rpol, self.c_peaks):
            row.addWidget(c, 1)
        v.addLayout(row)
        v.addSpacing(6)
        bar = QHBoxLayout()
        bar.addWidget(QLabel("Plot"))
        self.view = QComboBox()
        self.view.addItems(["DRT", "Residuals", "Both"])
        self.view.setMinimumWidth(120)
        self.view.currentIndexChanged.connect(lambda _: self.refresh())
        bar.addWidget(self.view)
        bar.addStretch(1)
        v.addLayout(bar)
        v.addWidget(self.plot, 1)
        self._sp.addWidget(box)
        self._sp.setStretchFactor(1, 1)
        self.cards = True

    def export(self):
        if self._last is None:
            return
        s, d = self._last
        from ..output import safe_stem

        folder = self.win.output_dir([s])
        folder.mkdir(parents=True, exist_ok=True)
        path, _ = QFileDialog.getSaveFileName(self, "Export DRT",
                                              str(folder / f"{safe_stem(s.name)}_drt.csv"),
                                              "CSV (*.csv)")
        if path:
            pd.DataFrame({"tau_s": d.tau, "f_Hz": 1 / (2 * np.pi * d.tau),
                          "gamma_Ohm": d.gamma}).to_csv(path, index=False)
            self.win.log(f"Saved {path}")


# ======================================================================= Series

class SeriesPanel(Panel):
    def __init__(self, win):
        super().__init__(win)
        top = QWidget()
        tl = QVBoxLayout(top)
        row = QHBoxLayout()
        self.circ_lab = QLabel()
        row.addWidget(self.circ_lab, 1)
        self.b_seq = QPushButton("Fit selected (sequential)")
        self.b_seq.setToolTip("Each fit starts from the previous temperature; poor fits are "
                              "redone with the global auto-fit.")
        self.b_glob = QPushButton("Global fit (shared parameters)")
        self.b_glob.setToolTip("Fits all selected spectra together; ticked parameters take one "
                               "value for the whole series.")
        row.addWidget(self.b_seq)
        row.addWidget(self.b_glob)
        tl.addLayout(row)
        row = QHBoxLayout()
        self.shared = QListWidget()
        self.shared.setMaximumHeight(90)
        self.shared.setToolTip("Parameters shared in a global fit")
        box = QGroupBox("Shared in global fit")
        QVBoxLayout(box).addWidget(self.shared)
        row.addWidget(box)
        self.assign = {}
        for lab in ("bulk", "gb", "total"):
            lw = QListWidget()
            lw.setMaximumHeight(90)
            self.assign[lab] = lw
            box = QGroupBox({"bulk": "Bulk R", "gb": "Grain-boundary R", "total": "Total R"}[lab])
            QVBoxLayout(box).addWidget(lw)
            lw.itemChanged.connect(self.refresh_results)
            row.addWidget(box)
        tl.addLayout(row)
        self.table = QTableWidget()
        self.table.setMinimumHeight(160)
        self.table.verticalHeader().setVisible(False)
        tl.addWidget(self.table)
        row = QHBoxLayout()
        self.param = QComboBox()
        self.param.setToolTip("Parameter plotted against temperature")
        self.param.currentIndexChanged.connect(self.refresh_results)
        self.use_vft = QCheckBox("Also fit VFT")
        self.use_vft.toggled.connect(self.refresh_results)
        self.excl = QLineEdit()
        self.excl.setPlaceholderText("exclude T (°C), e.g. -10, 0")
        self.excl.editingFinished.connect(self.refresh_results)
        b = QPushButton("Export table…")
        b.clicked.connect(self.export)
        b_rep = QPushButton("Series report (PDF)…")
        b_rep.clicked.connect(self.series_pdf)
        row.addWidget(QLabel("Plot parameter"))
        row.addWidget(self.param)
        row.addWidget(self.use_vft)
        row.addWidget(QLabel("Arrhenius:"))
        row.addWidget(self.excl)
        row.addWidget(b)
        row.addWidget(b_rep)
        tl.addLayout(row)
        self.arr = PlotCanvas(self, (5, 4))
        self.par = PlotCanvas(self, (5, 4))
        self.sview = QComboBox()
        self.sview.addItems(["Arrhenius", "Parameter vs T", "Both"])
        self.sview.setToolTip("Which series plot to show")

        def _sv(_=None):
            t = self.sview.currentText()
            self.arr.setVisible(t != "Parameter vs T")
            self.par.setVisible(t != "Arrhenius")
        self.sview.currentIndexChanged.connect(_sv)
        row.insertWidget(0, self.sview)
        row.insertWidget(0, QLabel("Plot"))
        bottom = QSplitter()
        bottom.addWidget(self.arr)
        bottom.addWidget(self.par)
        self.summary = QLabel("")
        self.summary.setWordWrap(True)
        tl.addWidget(self.summary)
        sp = QSplitter(Qt.Vertical)
        sp.addWidget(top)
        sp.addWidget(bottom)
        sp.setStretchFactor(1, 1)
        QVBoxLayout(self).addWidget(sp)
        self.sview.setCurrentText("Both")
        self.b_seq.clicked.connect(self.fit_sequential)
        self.b_glob.clicked.connect(self.fit_global)
        self._circ = None
        self.df = None

    def circuit(self):
        try:
            return Circuit(self.win.project.settings["circuit"])
        except CircuitError:
            return None

    def _fill_lists(self, c):
        from ..circuits import pretty_param
        if self._circ == c.string:
            return
        self._circ = c.string
        res = c.resistors()
        # a leading R0 is the series/lead resistance in the presets; otherwise
        # the first resistor is the bulk
        # the first resistor in series (R1 in EC-Lab numbering, R0/Ro in old
        # projects) is the series/lead resistance when the circuit starts with it
        lead = bool(res) and (res[0] in ("R0", "Ro", "Rs")
                              or c.string.startswith(res[0] + "-"))
        body = res[1:] if lead else res
        defaults = {"bulk": body[0:1], "gb": body[1:2], "total": body[0:2]}
        for lab, lw in self.assign.items():
            lw.blockSignals(True)
            lw.clear()
            for r in res:
                it = QListWidgetItem(pretty_param(r))
                it.setData(Qt.UserRole, r)
                it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
                it.setCheckState(Qt.Checked if r in defaults[lab] else Qt.Unchecked)
                lw.addItem(it)
            lw.blockSignals(False)
        self.shared.clear()
        for n in c.param_names:
            it = QListWidgetItem(pretty_param(n))
            it.setData(Qt.UserRole, n)
            it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
            it.setCheckState(Qt.Unchecked)
            self.shared.addItem(it)
        self.param.blockSignals(True)
        self.param.clear()
        for n in c.param_names:
            self.param.addItem(pretty_param(n), n)
        res_params = [n for n in c.param_names if n in res[1:2] or n == f"{res[1]}_R"] if len(res) > 1 else []
        if res_params:
            self.param.setCurrentIndex(max(self.param.findData(res_params[0]), 0))
        self.param.blockSignals(False)

    def _checked(self, lw):
        return [lw.item(i).data(Qt.UserRole) or lw.item(i).text() for i in range(lw.count())
                if lw.item(i).checkState() == Qt.Checked]

    def fit_sequential(self):
        c = self.circuit()
        sel = [s for s in self.win.selected() if s.n_active >= 8]
        if c is None or not sel:
            return
        w = self.win.project.settings.get("weighting", "modulus")
        work = [s.active() for s in sel]

        def done(fits):
            self.win.log(f"Fitted {len(fits)} spectra sequentially with {c.string}")
            self.win.record_fits({s.name: r for s, r in zip(sel, fits)}, "series fit")

        opts = self.win.fitp.fit_options()
        self.win.run_task(lambda progress: fit_series(work, c, weighting=w, progress=progress,
                                                      **opts),
                          done, "Fitting series")

    def fit_global(self):
        from ..analysis import global_fit

        c = self.circuit()
        sel = [s for s in self.win.selected() if s.n_active >= 8]
        shared = self._checked(self.shared)
        if c is None or len(sel) < 2:
            QMessageBox.information(self, "Global fit", "Select at least two spectra.")
            return
        if not shared:
            QMessageBox.information(self, "Global fit", "Tick at least one shared parameter.")
            return
        w = self.win.project.settings.get("weighting", "modulus")
        work = [s.active() for s in sel]
        init = [self.win.project.fits.get(s.name) for s in sel]
        if any(r is None or r.circuit.string != c.string for r in init):
            init = None

        def done(fits):
            self.win.log("Global fit done; shared: " + ", ".join(shared))
            self.win.record_fits({s.name: r for s, r in zip(sel, fits)}, "global fit")

        self.win.run_task(lambda: global_fit(work, c, shared, weighting=w, initial=init), done,
                          "Global fit")

    def refresh(self):
        c = self.circuit()
        if c is None:
            return
        self.circ_lab.setText(f"Circuit: <b>{c.paper}</b> (set it in the Circuit fit tab)")
        self._fill_lists(c)
        self.refresh_results()

    def refresh_results(self):
        c = self.circuit()
        if c is None:
            return
        pr = self.win.project
        specs = [s for s in pr.spectra if (r := pr.fits.get(s.name)) is not None
                 and r.circuit.string == c.string]
        if not specs:
            self.table.setRowCount(0)
            self.arr.message("Fit a series to see the Arrhenius plot.")
            self.par.message("")
            self.df = None
            return
        fits = [pr.fits[s.name] for s in specs]
        assign = {k: self._checked(lw) for k, lw in self.assign.items()}
        assign = {k: v for k, v in assign.items() if v}
        df = results_table(specs, fits, pr.thickness_cm, pr.area_cm2, assign)
        if df["T_C"].notna().any():
            df = df.sort_values("T_C").reset_index(drop=True)
        self.df = df
        cols = [col for col in df.columns if not col.endswith("_err%") or col.startswith("R")]
        self.table.setColumnCount(len(cols))
        from ..circuits import pretty_param

        def _head(col):
            if col.endswith("_err%"):
                return f"Δ{pretty_param(col[:-5])} %"
            m = {"T_C": "T / °C", "chi2": "χ²", "spectrum": "Spectrum"}.get(col)
            if m:
                return m
            if col.startswith("sigma_") and col.endswith("_Scm"):
                return f"σ {col[6:-4]} / S cm⁻¹"
            if col in ("R_bulk", "R_gb", "R_total"):
                return f"R {col[2:]} / Ω"
            if col.endswith("_Ceff"):
                return f"C_eff({pretty_param(col[:-5])}) / F"
            if col.endswith("_fpeak"):
                return f"f_max({pretty_param(col[:-6])}) / Hz"
            if col == "n_points":
                return "Points"
            return pretty_param(col)
        self.table.setHorizontalHeaderLabels([_head(c) for c in cols])
        self.table.setRowCount(len(df))
        for i, row in df.iterrows():
            for j, col in enumerate(cols):
                v = row[col]
                txt = v if isinstance(v, str) else ("" if pd.isna(v) else
                                                    (f"{v:.1f}" if col.endswith("%") else fmt(v)))
                it = readonly_item(str(txt), not isinstance(v, str))
                if col.endswith("_err%") and not pd.isna(v) and v > 50:
                    it.setForeground(Qt.red)
                self.table.setItem(i, j, it)
        self.table.resizeColumnsToContents()

        excl = [parse_float(x) for x in self.excl.text().split(",") if x.strip()]
        sub = df[df["T_C"].notna() & ~df["T_C"].isin([x for x in excl if x is not None])]
        fig = self.arr.fig
        fig.clear()
        ax = fig.add_subplot(111)
        lines = []
        if len(sub) >= 2 and assign:
            sets, afits = {}, {}
            self._afits = afits
            for lab in assign:
                col = f"sigma_{lab}_Scm"
                sets[lab] = sub[col].to_numpy()
                try:
                    a = arrhenius(sub["T_C"], sub[col])
                    afits[lab] = a
                    lines.append(f"<b>{lab}</b>: Ea = {pm(a['Ea_eV'], a['Ea_err_eV'])} eV, "
                                 f"σ(25 °C) = {sci(a['sigma_ref'], 4)} S/cm, R² = {a['r2']:.4f}")
                    if self.use_vft.isChecked() and len(sub) >= 4:
                        v = vft(sub["T_C"], sub[col])
                        lines.append(f"&nbsp;&nbsp;VFT: B = {v['B_K']:.0f} K, T0 = {v['T0_K']:.0f} K, "
                                     f"R² = {v['r2']:.4f}")
                except ValueError as exc:
                    lines.append(f"{lab}: {exc}")
            P.arrhenius_plot(ax, sub["T_C"].to_numpy(), sets, afits)
        else:
            ax.axis("off")
            ax.text(0.5, 0.5, "Need temperatures and an R assignment", ha="center",
                    transform=ax.transAxes, color=P.INK2)
        self.arr.draw()
        self.summary.setText("<br>".join(lines))

        name = self.param.currentData() or self.param.currentText()
        fig = self.par.fig
        fig.clear()
        ax = fig.add_subplot(111)
        if name and name in df and df["T_C"].notna().any():
            ax.errorbar(df["T_C"], df[name], yerr=df[name] * df[f"{name}_err%"] / 100,
                        fmt="o-", ms=6, color=P.BLUE, mec="white", capsize=3, lw=1.2)
            ax.set_xlabel("T / °C")
            ax.set_ylabel(self.param.currentText())
            if (df[name] > 0).all() and df[name].max() / df[name].min() > 20:
                ax.set_yscale("log")
        self.par.draw()

    def series_pdf(self):
        from ..report import series_report

        c = self.circuit()
        pr = self.win.project
        specs = [x for x in pr.spectra if (r := pr.fits.get(x.name)) is not None
                 and r.circuit.string == c.string]
        if len(specs) < 2:
            QMessageBox.information(self, "Series report", "Fit at least two spectra first.")
            return
        assign = {k: self._checked(lw) for k, lw in self.assign.items()}
        assign = {k: v for k, v in assign.items() if v}
        excl = [x for x in (parse_float(t) for t in self.excl.text().split(",") if t.strip())
                if x is not None]
        from ..output import stamp

        folder = self.win.output_dir(specs)
        folder.mkdir(parents=True, exist_ok=True)
        default = str(folder / f"series_report_{stamp()}.pdf")
        path, _ = QFileDialog.getSaveFileName(self, "Save series report", default, "PDF (*.pdf)")
        if not path:
            return
        fits = [pr.fits[x.name] for x in specs]

        def job():
            return series_report(path, specs, fits, pr.thickness_cm, pr.area_cm2, assign, excl)

        self.win.run_task(job, lambda p: self.win.report_done([p]), "Writing series report")

    def export(self):
        if self.df is None:
            return
        pr = self.win.project
        names = set(self.df["spectrum"])
        folder = self.win.output_dir([x for x in pr.spectra if x.name in names])
        folder.mkdir(parents=True, exist_ok=True)
        path, _ = QFileDialog.getSaveFileName(self, "Export results",
                                              str(folder / "series_results.xlsx"),
                                              "Excel (*.xlsx);;CSV (*.csv);;LaTeX table (*.tex)")
        if not path:
            return
        if path.lower().endswith(".tex"):
            from ..latex import write_series_tex
            c = self.circuit()
            write_series_tex(path, self.df, getattr(self, "_afits", None),
                             c.paper if c else "")
        elif path.lower().endswith(".csv"):
            self.df.rename(columns=plain_column).to_csv(path, index=False)
        else:
            self.df.rename(columns=plain_column).to_excel(path, index=False)
        self.win.log(f"Saved {path}")


# ======================================================================= Simulator

class SimulatorPanel(Panel):
    def __init__(self, win):
        super().__init__(win)
        ctrl = QWidget()
        cl = QVBoxLayout(ctrl)
        self.circ = QLineEdit("R0-p(R1,CPE1)-p(R2,CPE2)-CPE3")
        self.circ.editingFinished.connect(self.circuit_changed)
        cl.addWidget(QLabel("Circuit"))
        cl.addWidget(self.circ)
        self.err = QLabel("")
        self.err.setProperty("role", "error")
        cl.addWidget(self.err)
        self.table = ParamTable()
        self.table.setMinimumHeight(250)
        cl.addWidget(self.table)
        f = QFormLayout()
        self.fmax = QLineEdit("7e6")
        self.fmin = QLineEdit("0.1")
        self.ppd = QSpinBox()
        self.ppd.setRange(2, 50)
        self.ppd.setValue(10)
        self.noise = QDoubleSpinBox()
        self.noise.setRange(0, 10)
        self.noise.setSingleStep(0.1)
        self.noise.setSuffix(" %")
        f.addRow("f max (Hz)", self.fmax)
        f.addRow("f min (Hz)", self.fmin)
        f.addRow("Points / decade", self.ppd)
        f.addRow("Noise", self.noise)
        cl.addLayout(f)
        b = QPushButton("Simulate")
        b.clicked.connect(self.simulate)
        b2 = QPushButton("Add to project as a spectrum")
        b2.clicked.connect(self.add)
        b3 = QPushButton("Copy values from current fit")
        b3.clicked.connect(self.from_fit)
        cl.addWidget(b)
        cl.addWidget(b2)
        cl.addWidget(b3)
        row = QHBoxLayout()
        b4 = QPushButton("Keep for overlay")
        b4.setToolTip("Keep this model on the plot and define the next one; overlay several "
                      "models with different values or circuits.")
        b4.clicked.connect(self.keep)
        b5 = QPushButton("Clear overlay")
        b5.clicked.connect(lambda: (self.kept.clear(), self.simulate()))
        row.addWidget(b4)
        row.addWidget(b5)
        cl.addLayout(row)
        self.live = QCheckBox("Update while editing values")
        self.live.setChecked(True)
        cl.addWidget(self.live)
        cl.addWidget(hint("Values left blank use typical NASICON-pellet magnitudes."))
        cl.addStretch()
        self.plot = PlotCanvas(self, (7, 6))
        sp = QSplitter()
        sp.addWidget(scroll(ctrl))
        sp.addWidget(self.plot)
        sp.setStretchFactor(1, 1)
        QVBoxLayout(self).addWidget(sp)
        self.c = None
        self.kept = []
        self.table.itemChanged.connect(
            lambda it: self.live.isChecked() and it.column() == 1 and self.simulate())
        self.circuit_changed()

    def keep(self):
        if self.c is None:
            return
        try:
            f, Z = self._make()
        except ValueError as exc:
            QMessageBox.warning(self, "Simulator", str(exc))
            return
        self.kept.append((f"#{len(self.kept) + 1} {self.c.string}", f, Z))
        self.simulate()

    def circuit_changed(self):
        try:
            self.c = Circuit(self.circ.text())
        except CircuitError as exc:
            self.err.setText(str(exc))
            return
        self.err.setText("")
        self.table.set_circuit(self.c, keep_bounds=False)
        typical = {"R": 1000.0, "C": 1e-9, "L": 1e-7, "Q": 1e-9, "n": 0.9, "tau": 1e-5, "b": 0.8}
        self.table.blockSignals(True)
        for i, k in enumerate(self.c.param_kinds):
            self.table.item(i, 1).setText(fmt(typical.get(k, 1.0)))
        self.table.blockSignals(False)
        self.simulate()

    def from_fit(self):
        s = self.win.current()
        r = self.win.project.fits.get(s.name) if s else None
        if r is None:
            return
        self.circ.setText(r.circuit.paper)
        self.circuit_changed()
        self.table.blockSignals(True)
        for i, v in enumerate(r.params):
            self.table.item(i, 1).setText(fmt(float(v), 5))
        self.table.blockSignals(False)
        self.simulate()

    def _make(self):
        vals = self.table.values()
        if any(v is None for v in vals):
            raise ValueError("Fill every parameter value")
        f = np.logspace(np.log10(parse_float(self.fmax.text()) or 1e6),
                        np.log10(parse_float(self.fmin.text()) or 0.1),
                        max(5, int(abs(np.log10((parse_float(self.fmax.text()) or 1e6)
                                                / (parse_float(self.fmin.text()) or 0.1)))
                                       * self.ppd.value()) + 1))
        Z = self.c.impedance(vals, f)
        nz = self.noise.value() / 100
        if nz > 0:
            rng = np.random.default_rng()
            Z = Z + nz * np.abs(Z) * (rng.standard_normal(f.size) + 1j * rng.standard_normal(f.size))
        return f, Z

    def simulate(self):
        if self.c is None:
            return
        try:
            f, Z = self._make()
        except ValueError as exc:
            self.plot.message(str(exc))
            return
        fig = self.plot.fig
        fig.clear()
        gs = fig.add_gridspec(2, 2, height_ratios=[1.3, 1])
        a = fig.add_subplot(gs[0, :])
        b = fig.add_subplot(gs[1, 0])
        c = fig.add_subplot(gs[1, 1])
        cols = [P.ORANGE, P.AQUA, P.VIOLET, P.MAGENTA, P.YELLOW, P.GREEN, P.RED]
        for k, (lab, fk, Zk) in enumerate(self.kept):
            col = cols[k % len(cols)]
            a.plot(Zk.real, -Zk.imag, "-", lw=1.3, color=col, label=lab)
            b.loglog(fk, np.abs(Zk), "-", color=col, lw=1.3)
            c.semilogx(fk, -np.angle(Zk, deg=True), "-", color=col, lw=1.3)
        a.plot(Z.real, -Z.imag, "o-", ms=3, lw=1.2, color=P.BLUE, label="current")
        a.set_xlabel("Z′ / Ω")
        a.set_ylabel("−Z″ / Ω")
        zoom_to_arcs(a, Z)
        if self.kept:
            a.legend(fontsize=7)
        b.loglog(f, np.abs(Z), "-", color=P.BLUE, lw=2)
        b.set_xlabel("f / Hz")
        b.set_ylabel("|Z| / Ω")
        c.semilogx(f, -np.angle(Z, deg=True), "-", color=P.BLUE, lw=2)
        c.set_xlabel("f / Hz")
        c.set_ylabel("−phase / °")
        self.plot.draw()

    def add(self):
        if self.c is None:
            return
        try:
            f, Z = self._make()
        except ValueError as exc:
            QMessageBox.warning(self, "Simulator", str(exc))
            return
        self.win.add_spectra([Spectrum(f"sim {self.c.string}", f, Z)])
