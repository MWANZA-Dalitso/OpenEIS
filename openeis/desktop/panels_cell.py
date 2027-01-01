"""Cell-level tabs: interfacial ASR of symmetric cells and DC polarization."""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout,
                               QGroupBox, QHBoxLayout, QLabel, QLineEdit, QListWidget,
                               QListWidgetItem, QMessageBox, QPlainTextEdit, QPushButton,
                               QSpinBox, QSplitter, QTableWidget, QTableWidgetItem, QVBoxLayout,
                               QWidget)

from .. import plotting as P
from ..interface import X_KINDS, asr_table, auto_assign, interface_arrhenius, weighted_line, \
    x_values
from .common import PlotCanvas, fmt, hint, parse_float, pm, readonly_item, sci
from .panels import Panel, scroll


def _sci_edit(placeholder=""):
    e = QLineEdit()
    e.setPlaceholderText(placeholder)
    return e


# ======================================================================= ASR

class InterfacePanel(Panel):
    """Interfacial resistance and ASR of symmetric cells (Na|NZSP|Na)."""

    COLS = ["spectrum", "x", "R_el_Ohm", "R_int_Ohm", "R_int_err_Ohm", "ASR_Ohmcm2",
            "ASR_err_Ohmcm2", "C_int_F_cm2", "f_int_Hz", "interface", "chi2"]
    HEAD = ["Spectrum", "x", "R_el / Ω", "R_int / Ω", "± / Ω", "ASR / Ω cm²", "± / Ω cm²",
            "C_int / F cm⁻²", "f_int / Hz", "Interface", "χ²"]

    def __init__(self, win):
        super().__init__(win)
        self.df = None
        self.x_override = {}
        ctrl = QWidget()
        cl = QVBoxLayout(ctrl)
        cl.addWidget(hint(
            "Symmetric cell Na|electrolyte|Na: ASR of one interface = R_int · A / 2. "
            "Fit the spectra first (Circuit fit or Series tab), then select them in the list."))
        form = QFormLayout()
        self.scope = QComboBox()
        self.scope.addItems(["Selected spectra", "All fitted spectra"])
        form.addRow("Spectra", self.scope)
        self.n_if = QSpinBox()
        self.n_if.setRange(1, 2)
        self.n_if.setValue(2)
        self.n_if.setToolTip("2 for a symmetric two-electrode cell, 1 for a three-electrode "
                             "measurement of one interface")
        form.addRow("Interfaces in series", self.n_if)
        self.same_area = QCheckBox("same as the pellet")
        self.same_area.setChecked(True)
        self.area = QDoubleSpinBox()
        self.area.setDecimals(4)
        self.area.setRange(1e-4, 100)
        self.area.setSuffix(" cm²")
        self.area.setEnabled(False)
        self.same_area.toggled.connect(lambda on: (self.area.setEnabled(not on), self.refresh()))
        self.area.valueChanged.connect(self.refresh)
        row = QHBoxLayout()
        row.addWidget(self.area)
        row.addWidget(self.same_area)
        form.addRow("Electrode area", row)
        self.xkind = QComboBox()
        for k, v in X_KINDS.items():
            self.xkind.addItem(v, k)
        self.xkind.setCurrentIndex(1)
        self.xkind.setToolTip("Names such as cell_12h, cell_30min, day3, cycle5 are read "
                              "automatically. Double-click an x value in the table to edit it.")
        form.addRow("x axis", self.xkind)
        cl.addLayout(form)
        g = QGroupBox("Interface assignment")
        gl = QVBoxLayout(g)
        self.auto = QCheckBox("Automatic: arcs with C_eff ≥ 1e-7 F/cm²")
        self.auto.setChecked(True)
        gl.addWidget(self.auto)
        self.ifc = QListWidget()
        self.ifc.setMaximumHeight(110)
        self.ifc.setEnabled(False)
        gl.addWidget(QLabel("Interface resistors (manual)"))
        gl.addWidget(self.ifc)
        cl.addWidget(g)
        self.auto.toggled.connect(lambda on: (self.ifc.setEnabled(not on), self.refresh()))
        self.ifc.itemChanged.connect(lambda _: self.refresh())
        for w in (self.scope, self.xkind):
            w.currentIndexChanged.connect(self.refresh)
        self.n_if.valueChanged.connect(self.refresh)
        b_fit = QPushButton("Fit selected spectra (sequential)")
        b_fit.setToolTip("Uses the circuit set in the Circuit fit tab")
        b_fit.clicked.connect(lambda: self.win.series.fit_sequential())
        cl.addWidget(b_fit)
        row = QHBoxLayout()
        b_exp = QPushButton("Export table…")
        b_exp.clicked.connect(self.export)
        b_rep = QPushButton("ASR report (PDF)…")
        b_rep.clicked.connect(self.report)
        row.addWidget(b_exp)
        row.addWidget(b_rep)
        cl.addLayout(row)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        self.summary.setTextInteractionFlags(Qt.TextSelectableByMouse)
        cl.addWidget(self.summary)
        cl.addStretch(1)

        self.table = QTableWidget()
        self.table.verticalHeader().setVisible(False)
        self.table.itemChanged.connect(self._x_edited)
        self.plot = PlotCanvas(self, (5, 4))
        self.nyq = PlotCanvas(self, (5, 4))
        right = QSplitter(Qt.Vertical)
        right.addWidget(self.table)
        plots = QSplitter()
        plots.addWidget(self.plot)
        plots.addWidget(self.nyq)
        right.addWidget(plots)
        right.setStretchFactor(1, 2)
        sp = QSplitter()
        sp.addWidget(scroll(ctrl))
        sp.addWidget(right)
        sp.setStretchFactor(1, 1)
        QVBoxLayout(self).addWidget(sp)
        self._circ = None

    # ---------------------------------------------------------------- data
    def area_cm2(self):
        if self.same_area.isChecked():
            a = self.win.project.area_cm2
            self.area.blockSignals(True)
            self.area.setValue(a)
            self.area.blockSignals(False)
            return a
        return self.area.value()

    def spectra(self):
        pr = self.win.project
        src = self.win.selected() if self.scope.currentIndex() == 0 else pr.spectra
        return [s for s in src if s.name in pr.fits]

    def _fill_ifc(self, circuit, fits, area):
        if self._circ == circuit.string:
            return
        self._circ = circuit.string
        _, auto_ifc, _ = auto_assign(fits[0], area)
        self.ifc.blockSignals(True)
        self.ifc.clear()
        for r in circuit.resistors():
            it = QListWidgetItem(r)
            it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
            it.setCheckState(Qt.Checked if r in auto_ifc else Qt.Unchecked)
            self.ifc.addItem(it)
        self.ifc.blockSignals(False)

    def _manual(self):
        return [self.ifc.item(i).text() for i in range(self.ifc.count())
                if self.ifc.item(i).checkState() == Qt.Checked]

    def compute(self):
        pr = self.win.project
        specs = self.spectra()
        if not specs:
            return None
        fits = [pr.fits[s.name] for s in specs]
        area = self.area_cm2()
        common = Counter(r.circuit.string for r in fits).most_common(1)[0][0]
        c = next(r.circuit for r in fits if r.circuit.string == common)
        self._fill_ifc(c, [r for r in fits if r.circuit.string == common], area)
        kind = self.xkind.currentData()
        x = x_values(specs, kind)
        for i, s in enumerate(specs):
            if (s.name, kind) in self.x_override:
                x[i] = self.x_override[(s.name, kind)]
        interface = None if self.auto.isChecked() else self._manual()
        if interface == []:
            interface = None
        df = asr_table(specs, fits, area, x, interface=interface,
                       n_interfaces=self.n_if.value(), thickness_cm=pr.thickness_cm)
        return specs, fits, df, area

    def _x_edited(self, item):
        if item.column() != 1 or self.df is None:
            return
        v = parse_float(item.text())
        name = self.table.item(item.row(), 0).text()
        key = (name, self.xkind.currentData())
        if v is None:
            self.x_override.pop(key, None)
        else:
            self.x_override[key] = v
        self.refresh()

    # ---------------------------------------------------------------- display
    def x_label(self):
        return {"order": "Measurement", "time_name": "t / h", "time_file": "t / h",
                "cycle": "Cycle", "T": "T / °C"}[self.xkind.currentData()]

    def refresh(self, *_):
        out = self.compute()
        if out is None:
            self.df = None
            self.table.setRowCount(0)
            self.plot.message("Fit symmetric-cell spectra, then select them in the list.")
            self.nyq.message("")
            self.summary.setText("")
            return
        specs, fits, df, area = out
        self.df, self._specs, self._fits, self._area = df, specs, fits, area
        self.table.blockSignals(True)
        self.table.setColumnCount(len(self.COLS))
        self.table.setHorizontalHeaderLabels(self.HEAD)
        self.table.setRowCount(len(df))
        for i, row in df.iterrows():
            for j, col in enumerate(self.COLS):
                v = row.get(col, "")
                if col == "x":
                    it = QTableWidgetItem("" if not np.isfinite(v) else fmt(v))
                    it.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                    it.setToolTip("Double-click to edit")
                else:
                    txt = v if isinstance(v, str) else fmt(v)
                    it = readonly_item(str(txt), not isinstance(v, str))
                if col in ("R_int_Ohm", "ASR_Ohmcm2") and isinstance(row.get("at_bound"), str) \
                        and row["at_bound"]:
                    it.setForeground(Qt.red)
                    it.setToolTip("at a bound: not determined (" + row["at_bound"] + ")")
                self.table.setItem(i, j, it)
        self.table.blockSignals(False)
        self.table.resizeColumnsToContents()
        self._plot_asr(df)
        self._plot_nyq(specs, fits, df)

    def _plot_asr(self, df):
        fig = self.plot.fig
        fig.clear()
        ax = fig.add_subplot(111)
        ok = df[np.isfinite(df["x"]) & np.isfinite(df.get("ASR_Ohmcm2", np.nan))]
        lines = []
        kind = self.xkind.currentData()
        if len(ok):
            ok = ok.sort_values("x")
            ax.errorbar(ok["x"], ok["ASR_Ohmcm2"], yerr=ok["ASR_err_Ohmcm2"], fmt="o-", ms=6,
                        color=P.BLUE, mec=P.SURFACE, capsize=3, lw=1.2)
            a0, a1 = ok["ASR_Ohmcm2"].iloc[0], ok["ASR_Ohmcm2"].iloc[-1]
            lines.append(f"ASR: <b>{a0:.4g}</b> → <b>{a1:.4g}</b> Ω cm² "
                         f"({100 * (a1 - a0) / a0:+.1f} %)")
            if kind in ("time_name", "time_file") and len(ok) >= 2:
                try:
                    b, _, be, _, _ = weighted_line(ok["x"], ok["ASR_Ohmcm2"],
                                                   ok["ASR_err_Ohmcm2"].where(
                                                       ok["ASR_err_Ohmcm2"] > 0))
                    lines.append(f"Linear growth rate: {b:.3g} ± {be:.2g} Ω cm² per hour")
                except (ValueError, np.linalg.LinAlgError):
                    pass
            if kind == "T" and len(ok) >= 2:
                try:
                    a = interface_arrhenius(ok["x"], ok["ASR_Ohmcm2"], ok["ASR_err_Ohmcm2"])
                    lines.append(f"Interface Ea = <b>{pm(a['Ea_eV'], a['Ea_err_eV'])} eV</b>"
                                 f" (weighted, R² = {a['r2']:.4f}); ASR(25 °C) = "
                                 f"{a['ASR_ref']:.4g} Ω cm²")
                    self._arr = a
                except ValueError:
                    self._arr = None
            else:
                self._arr = None
        else:
            self._arr = None
            lines.append("No x values: choose another x axis or type them in the table.")
        ax.set_xlabel(self.x_label())
        ax.set_ylabel("ASR / Ω cm²")
        ax.set_title("Interfacial ASR", fontsize=10, loc="left")
        self.plot.draw()
        notes = sorted({n for n in df.get("note", []) if isinstance(n, str)})
        bound = [r["spectrum"] for _, r in df.iterrows()
                 if isinstance(r.get("at_bound"), str) and r["at_bound"]]
        if bound:
            notes.append("<span style='color:#d03b3b'>Interface resistance at a bound (not "
                         "determined) in: " + ", ".join(bound) + "</span>")
        self.summary.setText("<br>".join(lines + notes))

    def _plot_nyq(self, specs, fits, df):
        fig = self.nyq.fig
        fig.clear()
        ax = fig.add_subplot(111)
        import matplotlib

        cols = [P.BLUE, P.ORANGE, P.AQUA, P.VIOLET, P.MAGENTA, P.YELLOW]
        cmap = matplotlib.colormaps["viridis"]
        for k, (s, r) in enumerate(zip(specs, fits)):
            col = cols[k] if len(specs) <= len(cols) else cmap(k / max(1, len(specs) - 1))
            ff = np.logspace(np.log10(r.f.max()), np.log10(r.f.min()), 300)
            zf = r.circuit.impedance(r.params, ff)
            ax.plot(r.Z.real, -r.Z.imag, "o", ms=3, color=col, mec=P.SURFACE, mew=0.3,
                    label=s.name[:22])
            ax.plot(zf.real, -zf.imag, "-", lw=1.1, color=col)
            row = df[df["spectrum"] == s.name]
            if len(row) and isinstance(row["interface"].iloc[0], str):
                pairs = r.circuit.rc_pairs(r.params)
                for lab in row["interface"].iloc[0].split("+"):
                    if lab in pairs:
                        i = int(np.argmin(np.abs(np.log(ff / pairs[lab]["f_peak"]))))
                        ax.plot(zf.real[i], -zf.imag[i], "D", ms=5, color=P.ORANGE)
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_xlabel("Z′ / Ω")
        ax.set_ylabel("−Z″ / Ω")
        ax.set_title("Spectra (◆ = interface arc apex)", fontsize=10, loc="left")
        if len(specs) <= 8:
            ax.legend(fontsize=7, frameon=False)
        self.nyq.draw()

    # ---------------------------------------------------------------- output
    def _folder(self):
        folder = self.win.output_dir(self._specs)
        folder.mkdir(parents=True, exist_ok=True)
        return folder

    def export(self):
        from ..output import stamp

        if self.df is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Export ASR table", str(self._folder() / f"interface_ASR_{stamp()}.csv"),
            "CSV (*.csv);;Excel (*.xlsx)")
        if not path:
            return
        df = self.df.rename(columns={"x": self.x_label()})
        df.to_excel(path, index=False) if path.lower().endswith(".xlsx") else \
            df.to_csv(path, index=False)
        self.win.log(f"Saved {path}")

    def report(self):
        from ..output import stamp
        from ..report import asr_report

        if self.df is None:
            QMessageBox.information(self, "ASR report", "Fit and select the spectra first.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Save ASR report", str(self._folder() / f"interface_ASR_{stamp()}.pdf"),
            "PDF (*.pdf)")
        if not path:
            return
        df, specs, fits, area, xl, arr = (self.df.copy(), list(self._specs), list(self._fits),
                                          self._area, self.x_label(), self._arr)
        csv = Path(path).with_suffix(".csv")

        def job():
            df.rename(columns={"x": xl}).to_csv(csv, index=False)
            return asr_report(path, df, specs, fits, area, xl, arr)

        self.win.run_task(job, lambda p: self.win.report_done([p, csv]), "Writing ASR report")


# ======================================================================= DC polarization

class DCPanel(Panel):
    """Chronoamperometry: electronic conductivity and transference numbers."""

    def __init__(self, win):
        super().__init__(win)
        self.data = {}            # name -> Chrono
        self.result = None
        ctrl = QWidget()
        cl = QVBoxLayout(ctrl)
        cl.addWidget(hint(
            "Ion-blocking electrodes (Au, Pt, steel): σₑ = I_ss·L/(ΔV·A) and t_ion = 1 − σₑ/σ. "
            "Na|electrolyte|Na: Bruce–Vincent t₊ with the interfacial resistances from EIS "
            "before and after polarization. Pellet thickness and area come from the Spectra "
            "panel."))
        row = QHBoxLayout()
        b = QPushButton("Import transient…")
        b.clicked.connect(self.import_files)
        b2 = QPushButton("Remove")
        b2.clicked.connect(self.remove)
        row.addWidget(b)
        row.addWidget(b2)
        cl.addLayout(row)
        self.list = QListWidget()
        self.list.setMaximumHeight(110)
        self.list.currentRowChanged.connect(lambda _: self.analyse())
        cl.addWidget(self.list)
        form = QFormLayout()
        self.mode = QComboBox()
        self.mode.addItem("Ion-blocking electrodes (σₑ, t_ion)", "blocking")
        self.mode.addItem("Non-blocking Na electrodes (Bruce–Vincent t₊)", "nonblocking")
        self.mode.currentIndexChanged.connect(self._mode_changed)
        form.addRow("Experiment", self.mode)
        self.v_file = QCheckBox("from the file")
        self.v_file.setChecked(True)
        self.volt = QDoubleSpinBox()
        self.volt.setDecimals(4)
        self.volt.setRange(1e-4, 20)
        self.volt.setValue(0.5)
        self.volt.setSuffix(" V")
        self.volt.setEnabled(False)
        self.v_file.toggled.connect(lambda on: self.volt.setEnabled(not on))
        row = QHBoxLayout()
        row.addWidget(self.volt)
        row.addWidget(self.v_file)
        form.addRow("ΔV", row)
        self.tail = QSpinBox()
        self.tail.setRange(2, 50)
        self.tail.setValue(10)
        self.tail.setSuffix(" % of run")
        self.tail.setToolTip("I_ss is the mean current over this last part of the run")
        form.addRow("Steady-state window", self.tail)
        self.drift = QDoubleSpinBox()
        self.drift.setRange(0.01, 100)
        self.drift.setValue(1.0)
        self.drift.setSuffix(" %/h")
        self.drift.setToolTip("Warn when the current still drifts faster than this")
        form.addRow("Drift limit", self.drift)
        cl.addLayout(form)

        self.g_block = QGroupBox("Total conductivity (for t_ion)")
        fb = QFormLayout(self.g_block)
        self.sig = _sci_edit("e.g. 1.2e-3")
        fb.addRow("σ_total / S cm⁻¹", self.sig)
        b = QPushButton("From the current spectrum's fit")
        b.setToolTip("σ = L/(A·ΣR) with the 'Total R' resistors ticked in the Series tab "
                     "(all resistors if none are ticked)")
        b.clicked.connect(self.sigma_from_fit)
        fb.addRow(b)
        cl.addWidget(self.g_block)

        self.g_nb = QGroupBox("Interfacial resistances from EIS (whole cell)")
        fn = QFormLayout(self.g_nb)
        self.before = QComboBox()
        self.after = QComboBox()
        fn.addRow("EIS before", self.before)
        fn.addRow("EIS after", self.after)
        b = QPushButton("Take R₀, R_ss and R_total from these fits")
        b.clicked.connect(self.r_from_fits)
        fn.addRow(b)
        self.r0 = _sci_edit("Ω")
        self.rss = _sci_edit("Ω")
        self.rt0 = _sci_edit("Ω, optional: I₀ = ΔV/R_total")
        fn.addRow("R₀ (interface, before)", self.r0)
        fn.addRow("R_ss (interface, after)", self.rss)
        fn.addRow("R_total before", self.rt0)
        cl.addWidget(self.g_nb)
        for e in (self.sig, self.r0, self.rss, self.rt0):
            e.editingFinished.connect(self.analyse)
        for w in (self.volt, self.drift):
            w.valueChanged.connect(self.analyse)
        self.tail.valueChanged.connect(self.analyse)
        self.v_file.toggled.connect(self.analyse)
        row = QHBoxLayout()
        b = QPushButton("Analyse")
        b.clicked.connect(self.analyse)
        b_rep = QPushButton("Report (PDF)…")
        b_rep.clicked.connect(self.report)
        b_exp = QPushButton("Export CSV…")
        b_exp.clicked.connect(self.export)
        for w in (b, b_rep, b_exp):
            row.addWidget(w)
        cl.addLayout(row)
        cl.addStretch(1)

        self.out = QPlainTextEdit()
        self.out.setReadOnly(True)
        self.out.setMinimumHeight(150)
        self.plot = PlotCanvas(self, (7, 5))
        right = QSplitter(Qt.Vertical)
        right.addWidget(self.plot)
        right.addWidget(self.out)
        right.setStretchFactor(0, 3)
        sp = QSplitter()
        sp.addWidget(scroll(ctrl))
        sp.addWidget(right)
        sp.setStretchFactor(1, 1)
        QVBoxLayout(self).addWidget(sp)
        self._mode_changed()

    # ---------------------------------------------------------------- inputs
    def _mode_changed(self, *_):
        blocking = self.mode.currentData() == "blocking"
        self.g_block.setVisible(blocking)
        self.g_nb.setVisible(not blocking)
        self.analyse()

    def refresh(self):
        pr = self.win.project
        names = [s.name for s in pr.spectra if s.name in pr.fits]
        for cb in (self.before, self.after):
            cur = cb.currentText()
            cb.blockSignals(True)
            cb.clear()
            cb.addItems(names)
            if cur in names:
                cb.setCurrentText(cur)
            elif cb is self.after and names:
                cb.setCurrentIndex(len(names) - 1)
            cb.blockSignals(False)

    def import_files(self):
        from ..dcpol import read_chrono
        from ..output import data_folder

        paths, _ = QFileDialog.getOpenFileNames(
            self, "Import DC polarization data", self.win.settings.value("last_dir", ""),
            "Chronoamperometry (*.mpt *.dta *.DTA *.txt *.csv *.dat *.xlsx *.xls);;All files (*)")
        for p in paths:
            try:
                ch = read_chrono(p)
            except Exception as exc:  # noqa: BLE001
                self.win.log(f"Could not read {Path(p).name}: {exc}")
                QMessageBox.warning(self, "DC polarization", f"{Path(p).name}: {exc}")
                continue
            ch.meta["source_file"] = str(Path(p).resolve())
            ch.meta["source_dir"] = str(data_folder(p))
            name = ch.name
            k = 2
            while name in self.data:
                name = f"{ch.name} ({k})"
                k += 1
            ch.name = name
            self.data[name] = ch
            self.list.addItem(name)
            self.win.log(f"{name}: {ch.t.size} points over {(ch.t[-1] - ch.t[0]) / 3600:.3g} h; "
                         f"{ch.meta.get('columns', '')}")
        if paths:
            self.list.setCurrentRow(self.list.count() - 1)

    def remove(self):
        it = self.list.currentItem()
        if it:
            self.data.pop(it.text(), None)
            self.list.takeItem(self.list.row(it))

    def current(self):
        it = self.list.currentItem()
        return self.data.get(it.text()) if it else None

    def sigma_from_fit(self):
        from ..series import conductivity

        s = self.win.current()
        pr = self.win.project
        r = pr.fits.get(s.name) if s else None
        if r is None:
            QMessageBox.information(self, "σ_total", "Fit the current spectrum first.")
            return
        names = self.win.series._checked(self.win.series.assign["total"]) \
            if self.win.series._circ == r.circuit.string else []
        names = [n for n in names if n in r.circuit.resistors()] or r.circuit.resistors()
        R = sum(r.circuit.resistance_of(n, r.params) for n in names)
        sig = float(conductivity(R, pr.thickness_cm, pr.area_cm2))
        self.sig.setText(f"{sci(sig, 5)}")
        self.win.log(f"σ_total from {s.name}: R = {' + '.join(names)} = {R:.4g} Ω → "
                     f"{sci(sig, 5)} S/cm")
        self.analyse()

    def r_from_fits(self):
        from ..interface import interfacial_asr

        pr = self.win.project
        rb, ra = pr.fits.get(self.before.currentText()), pr.fits.get(self.after.currentText())
        if rb is None or ra is None:
            QMessageBox.information(self, "Bruce–Vincent", "Fit the spectra measured before and "
                                    "after polarization first.")
            return
        a = pr.area_cm2
        ib = interfacial_asr(rb, a, n_interfaces=2)
        ia = interfacial_asr(ra, a, n_interfaces=2)
        self.r0.setText(f"{ib['R_int_Ohm']:.5g}")
        self.rss.setText(f"{ia['R_int_Ohm']:.5g}")
        rt = sum(rb.circuit.resistance_of(n, rb.params) for n in rb.circuit.resistors())
        self.rt0.setText(f"{rt:.5g}")
        self.win.log(f"Bruce–Vincent inputs: R₀ = {ib['R_int_Ohm']:.4g} Ω ({ib['interface']}), "
                     f"R_ss = {ia['R_int_Ohm']:.4g} Ω ({ia['interface']}), R_total = {rt:.4g} Ω")
        self.analyse()

    # ---------------------------------------------------------------- analysis
    def analyse(self, *_):
        from ..dcpol import analyse

        ch = self.current()
        if ch is None:
            self.result = None
            self.plot.message("Import a chronoamperometry file (EC-Lab .mpt, Gamry .DTA, "
                              "CSV/TXT or Excel).")
            self.out.setPlainText("")
            return
        pr = self.win.project
        mode = self.mode.currentData()
        V = None if self.v_file.isChecked() and ch.V is not None else self.volt.value()
        if self.v_file.isChecked() and ch.V is None:
            self.v_file.blockSignals(True)
            self.v_file.setChecked(False)
            self.volt.setEnabled(True)
            self.v_file.blockSignals(False)
        try:
            res = analyse(ch, mode, V=V, thickness_cm=pr.thickness_cm, area_cm2=pr.area_cm2,
                          sigma_total=parse_float(self.sig.text()),
                          R0=parse_float(self.r0.text()), Rss=parse_float(self.rss.text()),
                          R_total0=parse_float(self.rt0.text()),
                          tail=self.tail.value() / 100, drift_limit=self.drift.value())
        except Exception as exc:  # noqa: BLE001
            self.result = None
            self.out.setPlainText(f"Error: {exc}")
            return
        self.result = res
        lines = [f"{k}: {v}" for k, v in res.rows()]
        if res.warnings:
            lines += [""] + ["⚠ " + w for w in res.warnings]
        self.out.setPlainText("\n".join(lines))
        self._draw(ch, res)

    def _draw(self, ch, res):
        fig = self.plot.fig
        fig.clear()
        gs = fig.add_gridspec(2, 1, height_ratios=[3, 1])
        ax = fig.add_subplot(gs[0])
        axv = fig.add_subplot(gs[1], sharex=ax)
        t_h = (ch.t - ch.t[0]) / 3600
        ax.semilogy(t_h, np.abs(ch.I), "-", lw=1.2, color=P.BLUE, label="|I|")
        if res.decay is not None:
            ax.semilogy((res.decay["t_fit"] - ch.t[0]) / 3600, np.abs(res.decay["I_fit"]), "--",
                        color=P.ORANGE, lw=1.2, label=f"{res.decay['n_exp']}-exp fit")
        ax.axhline(res.I_ss, color=P.GREEN, lw=1, label=f"I_ss = {sci(res.I_ss, 4)} A")
        t0 = t_h[-1] - self.tail.value() / 100 * (t_h[-1] - t_h[0])
        ax.axvspan(t0, t_h[-1], color=P.GREEN, alpha=0.1, lw=0)
        ax.set_ylabel("|I| / A")
        ax.legend(fontsize=8, frameon=False)
        ax.tick_params(labelbottom=False)
        if ch.V is not None:
            axv.plot(t_h, ch.V, "-", lw=1, color=P.VIOLET)
        else:
            axv.axhline(res.V_applied, color=P.VIOLET, lw=1)
        axv.set_ylabel("V / V")
        axv.set_xlabel("t / h")
        self.plot.draw()

    # ---------------------------------------------------------------- output
    def _folder(self, ch):
        folder = self.win.output_dir([ch])
        folder.mkdir(parents=True, exist_ok=True)
        return folder

    def report(self):
        from ..output import safe_stem, stamp
        from ..report import dc_report

        ch, res = self.current(), self.result
        if ch is None or res is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Save DC polarization report",
            str(self._folder(ch) / f"{safe_stem(ch.name)}_{stamp()}_DCpol.pdf"), "PDF (*.pdf)")
        if not path:
            return
        pr = self.win.project
        tail = self.tail.value() / 100
        csv = Path(path).with_suffix(".csv")

        def job():
            self._write_csv(csv, ch, res)
            return dc_report(path, ch, res, pr.thickness_cm, pr.area_cm2, tail)

        self.win.run_task(job, lambda p: self.win.report_done([p, csv]), "Writing DC report")

    @staticmethod
    def _write_csv(path, ch, res):
        import csv

        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            for k, v in res.rows():
                w.writerow([k, v])
            for wn in res.warnings:
                w.writerow(["warning", wn])
            w.writerow([])
            w.writerow(["t_s", "I_A"] + (["V_V"] if ch.V is not None else []))
            for i in range(ch.t.size):
                w.writerow([f"{ch.t[i]:.6g}", f"{ch.I[i]:.6e}"]
                           + ([f"{ch.V[i]:.6g}"] if ch.V is not None else []))

    def export(self):
        from ..output import safe_stem, stamp

        ch, res = self.current(), self.result
        if ch is None or res is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Export", str(self._folder(ch) / f"{safe_stem(ch.name)}_{stamp()}_DCpol.csv"),
            "CSV (*.csv)")
        if path:
            self._write_csv(path, ch, res)
            self.win.log(f"Saved {path}")
