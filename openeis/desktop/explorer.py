"""Data Explorer: several live views of the spectra at once.

Main view (any representation, overlay of the selected spectra, optional 3D
waterfall), Bode view, and live DRT and Kramers-Kronig views that update
while browsing through the spectra list.
"""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QCheckBox, QComboBox, QHBoxLayout, QLabel, QSplitter,
                               QVBoxLayout, QWidget)

from .. import plotting as P
from ..drt import compute_drt
from ..kk import lin_kk
from ..transforms import REPRESENTATIONS, representation
from .common import PlotCanvas
from .panels import Panel, zoom_to_arcs

BODE = "Bode (|Z| and phase)"


def _colors(n):
    import matplotlib

    base = [P.BLUE, P.ORANGE, P.AQUA, P.VIOLET, P.MAGENTA, P.YELLOW, P.GREEN, P.RED]
    if n <= len(base):
        return base[:n]
    cmap = matplotlib.colormaps["turbo"]
    return [cmap(0.08 + 0.84 * k / max(1, n - 1)) for k in range(n)]


class View(QWidget):
    """A canvas with a title row and an optional representation chooser."""

    def __init__(self, title, choices=None, default=None, figsize=(5, 4), on_change=None):
        super().__init__()
        v = QVBoxLayout(self)
        v.setContentsMargins(2, 2, 2, 2)
        v.setSpacing(2)
        row = QHBoxLayout()
        lab = QLabel(f"<b>{title}</b>")
        row.addWidget(lab)
        row.addStretch(1)
        self.choice = None
        if choices:
            self.choice = QComboBox()
            self.choice.addItems(choices)
            if default:
                self.choice.setCurrentText(default)
            if on_change:
                self.choice.currentIndexChanged.connect(on_change)
            row.addWidget(self.choice)
        v.addLayout(row)
        self.canvas = PlotCanvas(self, figsize)
        v.addWidget(self.canvas, 1)


class ExplorerPanel(Panel):
    def __init__(self, win):
        super().__init__(win)
        top = QHBoxLayout()
        self.mode = QComboBox()
        self.mode.addItems(["Current spectrum", "Overlay of selected spectra"])
        self.mode.setCurrentIndex(1)
        self.fitchk = QCheckBox("Show fits")
        self.fitchk.setChecked(True)
        self.live = QCheckBox("Live DRT and KK")
        self.live.setChecked(True)
        self.cut = QCheckBox("DRT without electrode spur")
        self.cut.setChecked(True)
        self.cut.setToolTip("Leave out the low-frequency blocking-electrode spur, which "
                            "otherwise dominates the DRT")
        self.three = QCheckBox("3D overlay")
        self.three_axis = QComboBox()
        self.three_axis.addItems(["Spectrum number", "Temperature"])
        self.three_axis.setToolTip("Third axis of the 3D overlay (user variables are listed "
                                   "too)")
        self.lam = QComboBox()
        self.lam.addItems(["λ = 1e-3", "λ = 1e-2", "λ = 1e-1"])
        self.lam.setCurrentIndex(1)
        self.lam.setToolTip("Regularisation of the live DRT (the DRT tab chooses λ "
                            "automatically)")
        # Compact row: the on/off options live in one drop-down menu.
        from PySide6.QtWidgets import QMenu, QToolButton, QWidgetAction
        opts = QToolButton()
        opts.setText("Options ▾")
        opts.setPopupMode(QToolButton.InstantPopup)
        menu = QMenu(opts)
        self.sidechk = QCheckBox("Side plots (Bode, DRT, KK)")
        self.sidechk.setChecked(True)
        for cb in (self.fitchk, self.sidechk, self.live, self.cut, self.three):
            wa = QWidgetAction(menu)
            cb.setStyleSheet("QCheckBox { padding: 4px 10px; }")
            wa.setDefaultWidget(cb)
            menu.addAction(wa)
        opts.setMenu(menu)
        self.opts = opts
        for w in (QLabel("Show"), self.mode, self.lam, self.three_axis, opts):
            top.addWidget(w)
        top.addStretch(1)
        self.info = QLabel()
        self.info.setProperty("role", "hint")
        top.addWidget(self.info)
        for w in (self.mode, self.three_axis, self.lam):
            w.currentIndexChanged.connect(self.refresh)
        for w in (self.fitchk, self.live, self.three, self.cut):
            w.toggled.connect(self.refresh)

        reps = ["Nyquist"] + [r for r in REPRESENTATIONS if r != "Nyquist"]
        self.main = View("Data", reps, "Nyquist", (7, 6), self.refresh)
        self.side = View("Second view", [BODE] + REPRESENTATIONS, BODE, (5, 3), self.refresh)
        self.drt = View("DRT (live)", ["γ vs τ", "γ vs f"], "γ vs τ", (5, 3), self.refresh)
        self.kk = View("Kramers–Kronig residuals (live)", None, None, (5, 3))
        right = QSplitter(Qt.Vertical)
        for w in (self.side, self.drt, self.kk):
            right.addWidget(w)
        sp = QSplitter()
        sp.addWidget(self.main)
        sp.addWidget(right)
        sp.setStretchFactor(0, 3)
        sp.setStretchFactor(1, 2)
        self.right = right
        self.sidechk.toggled.connect(right.setVisible)
        self.sidechk.toggled.connect(self.refresh)
        lay = QVBoxLayout(self)
        lay.addLayout(top)
        lay.addWidget(sp, 1)

    # ---------------------------------------------------------------- data
    def spectra(self):
        if self.mode.currentIndex() == 0:
            s = self.win.current()
            return [s] if s else []
        return self.win.selected()[:40]

    def _third(self, specs):
        key = self.three_axis.currentText()
        if key == "Temperature":
            vals = [s.T_C if s.T_C is not None else np.nan for s in specs]
            return np.array(vals, float), "T / °C"
        if key == "Spectrum number":
            return np.arange(1, len(specs) + 1, dtype=float), "spectrum"
        vals = []
        for s in specs:
            try:
                vals.append(float(s.meta.get("vars", {}).get(key)))
            except (TypeError, ValueError):
                vals.append(np.nan)
        return np.array(vals, float), key

    def refresh(self, *_):
        vars_ = self.win.project.variables()
        have = [self.three_axis.itemText(i) for i in range(self.three_axis.count())]
        if have[2:] != vars_:
            cur = self.three_axis.currentText()
            self.three_axis.blockSignals(True)
            self.three_axis.clear()
            self.three_axis.addItems(["Spectrum number", "Temperature"] + vars_)
            if cur in ["Spectrum number", "Temperature"] + vars_:
                self.three_axis.setCurrentText(cur)
            self.three_axis.blockSignals(False)
        self.three_axis.setEnabled(self.three.isChecked())
        specs = self.spectra()
        if not specs:
            for v in (self.main, self.side, self.drt, self.kk):
                v.canvas.message("Import spectra (Main ▸ Add, or drag files onto the window).")
            self.info.setText("")
            return
        cols = _colors(len(specs))
        self._draw_main(specs, cols)
        if not self.sidechk.isChecked():
            pass                      # side plots hidden: skip the live DRT/KK work
        else:
            self._draw_side(specs, cols)
        if not self.sidechk.isChecked():
            pass
        elif self.live.isChecked():
            self._draw_live(specs, cols)
        else:
            self.drt.canvas.message("Live DRT is off")
            self.kk.canvas.message("Live KK is off")
        n_fit = sum(1 for s in specs if s.name in self.win.project.fits)
        self.info.setText(f"{len(specs)} spectra shown, {n_fit} fitted")

    def _fit_Z(self, s, f):
        r = self.win.project.fits.get(s.name)
        if r is None or not self.fitchk.isChecked():
            return None
        return r.circuit.impedance(r.params, f)

    def _draw_main(self, specs, cols):
        pr = self.win.project
        kind = self.main.choice.currentText()
        fig = self.main.canvas.fig
        fig.clear()
        if self.three.isChecked() and len(specs) > 1:
            ax = fig.add_subplot(111, projection="3d")
            third, lab = self._third(specs)
            # leave out the electrode spur so the arcs are visible
            lims = []
            for s in specs:
                i = P.spur_onset(s.Z[s.mask])
                lims.append(1.25 * s.Z[s.mask].real[i] if i is not None else np.inf)
            xmax = max(lims) if np.isfinite(max(lims)) else np.inf
            for k, (s, c) in enumerate(zip(specs, cols)):
                m = s.mask & (s.Z.real <= xmax)
                y = np.full(m.sum(), third[k] if np.isfinite(third[k]) else k)
                ax.plot(s.Z.real[m], y, -s.Z.imag[m], "o", ms=2.5, color=c)
                zf = self._fit_Z(s, s.f)
                if zf is not None:
                    zf = zf[zf.real <= xmax]
                    ax.plot(zf.real, np.full(zf.size, y[0] if y.size else k), -zf.imag, "-",
                            lw=1.2, color=c)
            ax.set_xlabel("Z′ / Ω")
            ax.set_ylabel(lab)
            ax.set_zlabel("−Z″ / Ω")
            ax.set_facecolor(P.SURFACE)
            self.main.canvas.draw()
            return
        ax = fig.add_subplot(111)
        allZ = []
        for s, c in zip(specs, cols):
            m = s.mask
            x, y, xl, yl, lx, ly = representation(kind, s.f[m], s.Z[m], pr.thickness_cm,
                                                  pr.area_cm2)
            label = s.name if len(specs) <= 12 else None
            ax.plot(x, y, "o", ms=P.GRAPH["marker_size"], color=c, mec=P.SURFACE, mew=0.4,
                    label=label)
            if (~m).any():
                xm, ym, *_ = representation(kind, s.f[~m], s.Z[~m], pr.thickness_cm, pr.area_cm2)
                ax.plot(xm, ym, "x", ms=P.GRAPH["marker_size"] + 0.5, color=P.MASKED)
            ff = np.logspace(np.log10(s.f.max()), np.log10(s.f.min()), 300)
            zf = self._fit_Z(s, ff)
            if zf is not None:
                xf, yf, *_ = representation(kind, ff, zf, pr.thickness_cm, pr.area_cm2)
                ax.plot(xf, yf, "-", lw=P.GRAPH["line_width"] * (1 if len(specs) == 1 else .7),
                        color=P.ORANGE if len(specs) == 1 else c)
            allZ.append(s.Z[m])
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        if lx:
            ax.set_xscale("log")
        if ly:
            ax.set_yscale("log")
        if kind == "Nyquist":
            Zc = np.concatenate(allZ) if allZ else specs[0].Z
            biggest = max(allZ, key=lambda z: np.abs(z).max()) if allZ else Zc
            zoom_to_arcs(ax, biggest)
            ax.axhline(0, color=P.GRID, lw=0.8)
        if len(specs) <= 12:
            ax.legend(fontsize=7, ncol=1 if len(specs) < 7 else 2)
        if len(specs) == 1:
            ax.set_title(specs[0].name, loc="left", fontsize=10)
        self.main.canvas.draw()

    def _draw_side(self, specs, cols):
        pr = self.win.project
        kind = self.side.choice.currentText()
        fig = self.side.canvas.fig
        fig.clear()
        ax = fig.add_subplot(111)
        if kind == BODE:
            ax2 = ax.twinx()
            for s, c in zip(specs, cols):
                m = s.mask
                ax.loglog(s.f[m], np.abs(s.Z[m]), "o", ms=3, color=c, mec=P.SURFACE, mew=.3)
                ax2.semilogx(s.f[m], -np.angle(s.Z[m], deg=True), "s", ms=2.5, color=c,
                             alpha=.55)
                ff = np.logspace(np.log10(s.f.max()), np.log10(s.f.min()), 200)
                zf = self._fit_Z(s, ff)
                if zf is not None:
                    ax.loglog(ff, np.abs(zf), "-", lw=1.1, color=c)
                    ax2.semilogx(ff, -np.angle(zf, deg=True), "--", lw=1, color=c)
            ax.set_xlabel("f / Hz")
            ax.set_ylabel("|Z| / Ω  (●)")
            ax2.set_ylabel("−phase / °  (■)")
            ax2.grid(False)
        else:
            for s, c in zip(specs, cols):
                m = s.mask
                x, y, xl, yl, lx, ly = representation(kind, s.f[m], s.Z[m], pr.thickness_cm,
                                                      pr.area_cm2)
                ax.plot(x, y, "o", ms=3, color=c, mec=P.SURFACE, mew=.3)
                ff = np.logspace(np.log10(s.f.max()), np.log10(s.f.min()), 200)
                zf = self._fit_Z(s, ff)
                if zf is not None:
                    xf, yf, *_ = representation(kind, ff, zf, pr.thickness_cm, pr.area_cm2)
                    ax.plot(xf, yf, "-", lw=1.1, color=c)
            ax.set_xlabel(xl)
            ax.set_ylabel(yl)
            if lx:
                ax.set_xscale("log")
            if ly:
                ax.set_yscale("log")
        self.side.canvas.draw()

    def _draw_live(self, specs, cols):
        lam = [1e-3, 1e-2, 1e-1][self.lam.currentIndex()]
        x = "tau" if self.drt.choice.currentIndex() == 0 else "f"
        fd = self.drt.canvas.fig
        fd.clear()
        ad = fd.add_subplot(111)
        fk = self.kk.canvas.fig
        fk.clear()
        ak = fk.add_subplot(111)
        verdicts = []
        for s, c in zip(specs[:15], cols):
            a = s.active()
            if a.f.size < 8:
                continue
            try:
                kk = lin_kk(a.f, a.Z)
                ak.semilogx(a.f, 100 * kk.res_real, "o-", ms=2.5, lw=.8, color=c)
                ak.semilogx(a.f, 100 * kk.res_imag, "s--", ms=2.2, lw=.7, color=c, alpha=.6)
                verdicts.append(kk.mean_residual_pct)
                fd_, Zd_ = a.f, a.Z
                if self.cut.isChecked():
                    i = P.spur_onset(a.Z)
                    if i is not None and i >= 8:
                        fd_, Zd_ = a.f[:i + 1], a.Z[:i + 1]
                d = compute_drt(fd_, Zd_, lam=lam, include_C=bool(kk.capacitor)
                                and Zd_.size == a.Z.size)
                P.drt_plot(ad, d, x=x, color=c, annotate=len(specs) == 1)
            except Exception:  # noqa: BLE001
                continue
        ak.axhline(0, color=P.INK2, lw=.8)
        ak.set_xlabel("f / Hz")
        ak.set_ylabel("residual / %  (● real, ■ imag)")
        if verdicts:
            ak.set_title(f"mean |residual| {np.nanmean(verdicts):.3f} %", fontsize=9, loc="left")
        if x == "f":
            lo, hi = sorted(ad.get_xlim())
            ad.set_xlim(hi, lo)
        ad.set_title(f"λ = {lam:g}", fontsize=9, loc="left")
        self.drt.canvas.draw()
        self.kk.canvas.draw()
