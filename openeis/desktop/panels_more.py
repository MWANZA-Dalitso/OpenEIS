"""Result preview (fit parameters against any metadata) and Mott-Schottky."""
from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout,
                               QGroupBox, QHBoxLayout, QLabel, QLineEdit, QMessageBox,
                               QPushButton, QSplitter, QTableWidget, QVBoxLayout, QWidget)

from .. import plotting as P
from ..interface import weighted_line
from ..series import K_B, arrhenius, vft
from .common import PlotCanvas, fmt, hint, parse_float, readonly_item, sci
from .panels import Panel, scroll

FITS = ["none", "linear", "quadratic", "Arrhenius: ln(y·T) vs 1/T (σ)",
        "Arrhenius: ln(y) vs 1/T", "VFT (σ)", "power law: log y vs log x"]


def result_table(project, circuit=None) -> pd.DataFrame:
    """One row per fitted spectrum: metadata, parameters with errors, derived values."""
    pr = project
    rows = []
    for k, s in enumerate(pr.spectra):
        r = pr.fits.get(s.name)
        if r is None or (circuit and r.circuit.string != circuit):
            continue
        row = {"spectrum": s.name, "number": k + 1, "T_C": s.T_C,
               "1000/T (1/K)": 1000 / (s.T_C + 273.15) if s.T_C is not None else np.nan}
        for key, v in s.meta.get("vars", {}).items():
            row[key] = v
        rel = r.rel_err
        for n, v in zip(r.circuit.param_names, r.params):
            row[n] = float(v)
            row[f"{n}_err%"] = float(rel[n]) if n not in r.fixed else 0.0
        for lab, d in r.circuit.rc_pairs(r.params).items():
            row[f"C_eff({lab})"] = d["C_eff"]
            row[f"f_peak({lab})"] = d["f_peak"]
            row[f"σ({lab})"] = pr.thickness_cm / (d["R"] * pr.area_cm2)
            row[f"σ({lab})_err%"] = row.get(f"{lab}_err%", row.get(f"{lab}_R_err%", np.nan))
        res = r.circuit.resistors()
        if res:
            tot = sum(r.circuit.resistance_of(n, r.params) for n in res)
            row["R_sum"] = tot
            row["σ(R_sum)"] = pr.thickness_cm / (tot * pr.area_cm2)
        row["χ²"] = r.chi2
        rows.append(row)
    return pd.DataFrame(rows)


class ResultPreviewPanel(Panel):
    """Plot any fit result against any metadata and fit a model to the trend."""

    def __init__(self, win):
        super().__init__(win)
        self.df = None
        ctrl = QWidget()
        cl = QVBoxLayout(ctrl)
        cl.addWidget(hint("Fit results against temperature, spectrum number or any metadata "
                          "variable (Data ▸ Metadata). Error bars and fit weights come from "
                          "the fit uncertainties."))
        form = QFormLayout()
        self.circ = QComboBox()
        self.circ.setToolTip("Spectra fitted with this circuit")
        form.addRow("Circuit", self.circ)
        self.x = QComboBox()
        self.y = QComboBox()
        form.addRow("x", self.x)
        form.addRow("y", self.y)
        self.logx = QCheckBox("log x")
        self.logy = QCheckBox("log y")
        row = QHBoxLayout()
        row.addWidget(self.logx)
        row.addWidget(self.logy)
        form.addRow(row)
        self.model = QComboBox()
        self.model.addItems(FITS)
        form.addRow("Fit", self.model)
        self.weighted = QCheckBox("weight by the fit errors")
        self.weighted.setChecked(True)
        form.addRow(self.weighted)
        self.excl = QLineEdit()
        self.excl.setPlaceholderText("spectrum numbers to leave out, e.g. 1, 7")
        form.addRow("Exclude", self.excl)
        cl.addLayout(form)
        row = QHBoxLayout()
        b = QPushButton("Export table…")
        b.clicked.connect(self.export)
        row.addWidget(b)
        cl.addLayout(row)
        self.out = QLabel()
        self.out.setWordWrap(True)
        self.out.setTextInteractionFlags(Qt.TextSelectableByMouse)
        cl.addWidget(self.out)
        cl.addStretch(1)
        for w in (self.circ, self.x, self.y, self.model):
            w.currentIndexChanged.connect(self.redraw)
        for w in (self.logx, self.logy, self.weighted):
            w.toggled.connect(self.redraw)
        self.excl.editingFinished.connect(self.redraw)
        self.circ.currentIndexChanged.connect(self.refresh)
        self.plot = PlotCanvas(self, (6, 5))
        self.table = QTableWidget()
        self.table.verticalHeader().setVisible(False)
        right = QSplitter(Qt.Vertical)
        right.addWidget(self.plot)
        right.addWidget(self.table)
        right.setStretchFactor(0, 3)
        sp = QSplitter()
        sp.addWidget(scroll(ctrl))
        sp.addWidget(right)
        sp.setStretchFactor(1, 1)
        QVBoxLayout(self).addWidget(sp)

    def _set_items(self, cb, items, default=None):
        cur = cb.currentText()
        if [cb.itemText(i) for i in range(cb.count())] == items:
            return
        cb.blockSignals(True)
        cb.clear()
        cb.addItems(items)
        cb.setCurrentText(cur if cur in items else (default if default in items else
                                                    (items[0] if items else "")))
        cb.blockSignals(False)

    def refresh(self, *_):
        pr = self.win.project
        circs = [c for c, _ in Counter(r.circuit.string for r in pr.fits.values()).most_common()]
        self._set_items(self.circ, circs, pr.settings.get("circuit"))
        if not circs:
            self.df = None
            self.plot.message("Fit some spectra first.")
            self.table.setRowCount(0)
            return
        df = result_table(pr, self.circ.currentText())
        self.df = df
        num = [c for c in df.columns if c not in ("spectrum",) and not c.endswith("_err%")
               and pd.api.types.is_numeric_dtype(df[c])]
        xs = ["T_C", "1000/T (1/K)", "number"] + pr.variables()
        self._set_items(self.x, [c for c in xs if c in df.columns], "T_C")
        ys = [c for c in num if c not in ("number", "T_C", "1000/T (1/K)")]
        default = next((c for c in ys if c.startswith("σ(")), ys[0] if ys else None)
        self._set_items(self.y, ys, default)
        cols = [c for c in df.columns if not c.endswith("_err%")]
        self.table.setColumnCount(len(cols))
        self.table.setHorizontalHeaderLabels(cols)
        self.table.setRowCount(len(df))
        for i, row in df.iterrows():
            for j, c in enumerate(cols):
                v = row[c]
                self.table.setItem(i, j, readonly_item(v if isinstance(v, str) else fmt(v),
                                                       not isinstance(v, str)))
        self.table.resizeColumnsToContents()
        self.redraw()

    def redraw(self, *_):
        df = self.df
        if df is None or not len(df):
            return
        xn, yn = self.x.currentText(), self.y.currentText()
        if xn not in df or yn not in df:
            return
        excl = {int(v) for v in (parse_float(t) for t in self.excl.text().split(",") if t.strip())
                if v is not None}
        d = df[~df["number"].isin(excl)].copy()
        x = pd.to_numeric(d[xn], errors="coerce").to_numpy(float)
        y = pd.to_numeric(d[yn], errors="coerce").to_numpy(float)
        ecol = f"{yn}_err%"
        err = np.abs(y) * d[ecol].to_numpy(float) / 100 if ecol in d else np.full(y.size, np.nan)
        ok = np.isfinite(x) & np.isfinite(y)
        fig = self.plot.fig
        fig.clear()
        model = self.model.currentText()
        ax = fig.add_subplot(111)
        lines = []
        T = d["T_C"].to_numpy(float) if "T_C" in d else np.full(y.size, np.nan)
        try:
            if model.startswith("Arrhenius"):
                okT = ok & np.isfinite(T) & (y > 0)
                inv = 1000 / (T[okT] + 273.15)
                yy = np.log(y[okT] * (T[okT] + 273.15)) if "y·T" in model else np.log(y[okT])
                sy = err[okT] / y[okT] if self.weighted.isChecked() else None
                if sy is not None and not np.all(np.isfinite(sy) & (sy > 0)):
                    sy = None
                b, a, be, ae, r2 = weighted_line(inv / 1000, yy, sy)
                ax.errorbar(inv, yy, yerr=sy, fmt="o", ms=6, color=P.BLUE, mec=P.SURFACE,
                            capsize=3)
                xx = np.linspace(inv.min(), inv.max(), 50)
                ax.plot(xx, a + b * xx / 1000, "-", color=P.ORANGE, lw=1.5)
                ax.set_xlabel("1000 / T  (K⁻¹)")
                ax.set_ylabel(f"ln({yn}·T)" if "y·T" in model else f"ln({yn})")
                lines.append(f"Ea = <b>{-b * K_B:.4f} ± {be * K_B:.4f} eV</b>, R² = {r2:.5f}"
                             + ("  (weighted)" if sy is not None else ""))
                if "y·T" in model:
                    lines.append(f"{yn}(25 °C) = {sci(np.exp(a + b / 298.15) / 298.15, 5)}")
                self.plot.draw()
                self.out.setText("<br>".join(lines))
                return
            if model.startswith("VFT"):
                v = vft(T[ok], y[ok])
                lines.append(f"VFT: A = {sci(v['A_Scm'], 4)}, B = {v['B_K']:.0f} ± {v['B_err_K']:.0f} K "
                             f"({v['Ea_pseudo_eV']:.3f} eV), T0 = {v['T0_K']:.0f} K, "
                             f"R² = {v['r2']:.4f}")
                TT = np.linspace(np.nanmin(T[ok]), np.nanmax(T[ok]), 60) + 273.15
                ax.plot(TT - 273.15, v["A_Scm"] * np.exp(-v["B_K"] / (TT - v["T0_K"])), "-",
                        color=P.ORANGE)
                ax.set_yscale("log")
            elif model == "linear" or model == "quadratic":
                deg = 1 if model == "linear" else 2
                w = 1 / err[ok] if self.weighted.isChecked() and np.all(np.isfinite(err[ok])
                                                                         & (err[ok] > 0)) else None
                if ok.sum() > deg + 2:
                    c, cov = np.polyfit(x[ok], y[ok], deg, w=w, cov=True)
                else:
                    c, cov = np.polyfit(x[ok], y[ok], deg, w=w), None
                xx = np.linspace(x[ok].min(), x[ok].max(), 80)
                ax.plot(xx, np.polyval(c, xx), "-", color=P.ORANGE)
                errs = np.sqrt(np.diag(cov)) if cov is not None else np.full(deg + 1, np.nan)
                names = ["slope", "intercept"] if deg == 1 else ["a (x²)", "b (x)", "c"]
                lines.append(", ".join(f"{n} = {v:.5g} ± {e:.2g}" for n, v, e in
                                       zip(names, c, errs)))
            elif model.startswith("power"):
                okp = ok & (x > 0) & (y > 0)
                b, a, be, _, r2 = weighted_line(np.log10(x[okp]), np.log10(y[okp]))
                xx = np.logspace(np.log10(x[okp].min()), np.log10(x[okp].max()), 60)
                ax.plot(xx, 10 ** a * xx ** b, "-", color=P.ORANGE)
                lines.append(f"y = {10 ** a:.4g} · x^{b:.4f} (± {be:.2g}), R² = {r2:.4f}")
                ax.set_xscale("log")
                ax.set_yscale("log")
        except Exception as exc:  # noqa: BLE001
            lines.append(f"Fit failed: {exc}")
        ax.errorbar(x[ok], y[ok], yerr=np.where(np.isfinite(err[ok]), err[ok], 0), fmt="o",
                    ms=6, color=P.BLUE, mec=P.SURFACE, capsize=3, lw=1)
        for xi, yi, num in zip(x[ok], y[ok], d["number"].to_numpy()[ok]):
            ax.annotate(str(num), (xi, yi), xytext=(3, 3), textcoords="offset points",
                        fontsize=7, color=P.INK2)
        ax.set_xlabel(xn)
        ax.set_ylabel(yn)
        if self.logx.isChecked():
            ax.set_xscale("log")
        if self.logy.isChecked():
            ax.set_yscale("log")
        self.plot.draw()
        self.out.setText("<br>".join(lines))

    def export(self):
        from ..output import stamp

        if self.df is None:
            return
        pr = self.win.project
        folder = self.win.output_dir([s for s in pr.spectra if s.name in set(self.df["spectrum"])])
        folder.mkdir(parents=True, exist_ok=True)
        path, _ = QFileDialog.getSaveFileName(self, "Export results",
                                              str(folder / f"results_{stamp()}.xlsx"),
                                              "Excel (*.xlsx);;CSV (*.csv)")
        if path:
            (self.df.to_csv(path, index=False) if path.lower().endswith(".csv")
             else self.df.to_excel(path, index=False))
            self.win.log(f"Saved {path}")


# ======================================================================= Mott-Schottky

class MottSchottkyPanel(Panel):
    def __init__(self, win):
        super().__init__(win)
        self.res = None
        ctrl = QWidget()
        cl = QVBoxLayout(ctrl)
        cl.addWidget(hint("Select spectra measured at different DC bias. The bias is read from "
                          "the file (MT-Lab), a metadata variable named 'bias', or the name "
                          "(…_0.5V, …_-200mV). 1/C² against V gives the carrier density and "
                          "the flat-band potential."))
        form = QFormLayout()
        self.source = QComboBox()
        self.source.addItems(["C = −1/(ωZ″) at one frequency", "C from a fitted element"])
        form.addRow("Capacitance", self.source)
        self.f0 = QLineEdit("1000")
        form.addRow("Frequency / Hz", self.f0)
        self.elem = QComboBox()
        form.addRow("Fitted element", self.elem)
        self.eps = QDoubleSpinBox()
        self.eps.setRange(1, 10000)
        self.eps.setValue(10)
        self.eps.setDecimals(1)
        form.addRow("ε_r", self.eps)
        self.area = QDoubleSpinBox()
        self.area.setDecimals(4)
        self.area.setRange(1e-4, 100)
        self.same = QCheckBox("electrode area = pellet area")
        self.same.setChecked(True)
        self.area.setEnabled(False)
        self.same.toggled.connect(lambda on: (self.area.setEnabled(not on), self.refresh()))
        form.addRow("Area / cm²", self.area)
        form.addRow(self.same)
        self.T = QDoubleSpinBox()
        self.T.setRange(-273, 1500)
        self.T.setValue(25)
        form.addRow("T / °C", self.T)
        self.vmin = QLineEdit()
        self.vmax = QLineEdit()
        self.vmin.setPlaceholderText("all")
        self.vmax.setPlaceholderText("all")
        row = QHBoxLayout()
        row.addWidget(self.vmin)
        row.addWidget(QLabel("to"))
        row.addWidget(self.vmax)
        form.addRow("Linear range / V", row)
        cl.addLayout(form)
        b = QPushButton("Export…")
        b.clicked.connect(self.export)
        cl.addWidget(b)
        self.out = QLabel()
        self.out.setWordWrap(True)
        self.out.setTextInteractionFlags(Qt.TextSelectableByMouse)
        cl.addWidget(self.out)
        cl.addStretch(1)
        for w in (self.source, self.elem):
            w.currentIndexChanged.connect(self.refresh)
        for w in (self.f0, self.vmin, self.vmax):
            w.editingFinished.connect(self.refresh)
        for w in (self.eps, self.area, self.T):
            w.valueChanged.connect(self.refresh)
        self.plot = PlotCanvas(self, (7, 5))
        sp = QSplitter()
        sp.addWidget(scroll(ctrl))
        sp.addWidget(self.plot)
        sp.setStretchFactor(1, 1)
        QVBoxLayout(self).addWidget(sp)

    def refresh(self, *_):
        from ..mott_schottky import bias_of, capacitance_at, mott_schottky

        pr = self.win.project
        specs = self.win.selected()
        area = pr.area_cm2 if self.same.isChecked() else self.area.value()
        if self.same.isChecked():
            self.area.blockSignals(True)
            self.area.setValue(area)
            self.area.blockSignals(False)
        caps = sorted({lab for s in specs if (r := pr.fits.get(s.name)) is not None
                       for lab, d in r.circuit.rc_pairs(r.params).items()}
                      | {e.label for s in specs if (r := pr.fits.get(s.name)) is not None
                         for e in r.circuit.elements if e.kind in ("C", "CPE")})
        if [self.elem.itemText(i) for i in range(self.elem.count())] != caps:
            cur = self.elem.currentText()
            self.elem.blockSignals(True)
            self.elem.clear()
            self.elem.addItems(caps)
            if cur in caps:
                self.elem.setCurrentText(cur)
            self.elem.blockSignals(False)
        self.elem.setEnabled(self.source.currentIndex() == 1)
        self.f0.setEnabled(self.source.currentIndex() == 0)
        V, C, names, used_f = [], [], [], []
        f0 = parse_float(self.f0.text()) or 1000.0
        for s in specs:
            v = bias_of(s)
            if v is None:
                continue
            if self.source.currentIndex() == 0:
                a = s.active()
                c, fu = capacitance_at(a.f, a.Z, f0)
                used_f.append(fu)
            else:
                r = pr.fits.get(s.name)
                if r is None:
                    continue
                lab = self.elem.currentText()
                pairs = r.circuit.rc_pairs(r.params)
                if lab in pairs:
                    c = pairs[lab]["C_eff"]
                elif lab in [e.label for e in r.circuit.elements if e.kind == "C"]:
                    c = r.values[lab]
                elif f"{lab}_Q" in r.values:
                    c = r.values[f"{lab}_Q"]          # Q taken as C (n close to 1)
                else:
                    continue
            V.append(v)
            C.append(c)
            names.append(s.name)
        fig = self.plot.fig
        fig.clear()
        if len(V) < 2:
            self.res = None
            self.plot.message("Select at least two spectra with a known bias.")
            self.out.setText(f"{len(V)} of {len(specs)} selected spectra have a bias value.")
            return
        o = np.argsort(V)
        V, C, names = np.array(V)[o], np.array(C)[o], [names[i] for i in o]
        try:
            res = mott_schottky(V, C, area, self.eps.value(), self.T.value(),
                                parse_float(self.vmin.text()), parse_float(self.vmax.text()))
        except ValueError as exc:
            self.out.setText(str(exc))
            return
        self.res = (res, names, C)
        ax = fig.add_subplot(111)
        u = res["used"]
        ax.plot(V[u], res["invC2"][u], "o", ms=7, color=P.BLUE, mec=P.SURFACE, label="used")
        if (~u).any():
            ax.plot(V[~u], res["invC2"][~u], "o", ms=7, mfc="none", color=P.MASKED,
                    label="outside range")
        xx = np.linspace(min(V.min(), res["V_intercept"]), V.max(), 50)
        ax.plot(xx, res["slope"] * xx + res["intercept"], "-", color=P.ORANGE, lw=1.6)
        ax.axhline(0, color=P.INK2, lw=0.8)
        ax.set_xlabel("V / V")
        ax.set_ylabel("1/C²  /  cm⁴ F⁻²")
        ax.legend(fontsize=8)
        self.plot.draw()
        extra = (f" at {np.median(used_f):.4g} Hz" if used_f else "")
        self.out.setText(
            f"<b>{res['type']}-type</b>, N = <b>{sci(res['N_cm3'], 4)} cm⁻³</b><br>"
            f"V_fb = <b>{res['V_fb']:.4f} V</b> (intercept {res['V_intercept']:.4f} V "
            f"− kT/q)<br>slope {sci(res['slope'], 5)} cm⁴ F⁻² V⁻¹, R² = {res['r2']:.5f}, "
            f"{res['n_points']} points{extra}")

    def export(self):
        from ..output import stamp

        if self.res is None:
            return
        res, names, C = self.res
        specs = [s for s in self.win.project.spectra if s.name in names]
        folder = self.win.output_dir(specs)
        folder.mkdir(parents=True, exist_ok=True)
        path, _ = QFileDialog.getSaveFileName(self, "Export Mott–Schottky",
                                              str(folder / f"mott_schottky_{stamp()}.csv"),
                                              "CSV (*.csv)")
        if path:
            pd.DataFrame({"spectrum": names, "V": res["V"], "C_F": C,
                          "invC2_cm4F-2": res["invC2"], "used": res["used"]}).to_csv(
                path, index=False)
            with open(path, "a", encoding="utf-8") as fh:
                fh.write(f"\n# N_cm-3,{res['N_cm3']:.6e}\n# type,{res['type']}\n"
                         f"# V_fb,{res['V_fb']:.6f}\n# r2,{res['r2']:.6f}\n")
            self.win.log(f"Saved {path}")
