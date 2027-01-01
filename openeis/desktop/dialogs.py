"""Dialogs: import wizard, metadata, raw-data editor, parameter influence,
graph style templates, fit wizard, watch folder and plugins."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PySide6.QtCore import QSettings, Qt, QTimer
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QColorDialog, QComboBox,
                               QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog,
                               QFontComboBox, QFormLayout, QGroupBox, QHBoxLayout,
                               QHeaderView, QInputDialog, QLabel, QLineEdit, QListWidget,
                               QMessageBox, QPlainTextEdit, QPushButton, QSpinBox, QSplitter,
                               QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from .. import plotting as P
from ..readers import ROLES, preview_table, read_with_layout
from .common import PlotCanvas, fmt, hint, parse_float, readonly_item


def _buttons(dlg, ok_text="OK"):
    bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
    bb.button(QDialogButtonBox.Ok).setText(ok_text)
    bb.accepted.connect(dlg.accept)
    bb.rejected.connect(dlg.reject)
    return bb


# ======================================================================= import wizard

class ImportWizard(QDialog):
    """Read any column-based text file: choose header lines, separator and column roles."""

    def __init__(self, parent, path):
        super().__init__(parent)
        self.setWindowTitle(f"Import wizard – {Path(path).name}")
        self.resize(980, 640)
        self.path = path
        self.result_spectra = []
        st = QSettings("OpenEIS", "OpenEIS")
        v = QVBoxLayout(self)
        v.addWidget(hint("1. Skip the header lines.  2. Pick the separator.  3. Tell OpenEIS "
                         "what each column holds (row 'Role' above the preview).  Rows that "
                         "are not numbers are ignored. The layout is remembered for the next "
                         "file."))
        form = QHBoxLayout()
        self.skip = QSpinBox()
        self.skip.setRange(0, 10000)
        self.skip.setValue(st.value("wiz_skip", 0, type=int))
        self.delim = QComboBox()
        self.delim.addItems(["auto", "tab", "comma", "semicolon", "space"])
        self.delim.setCurrentText(st.value("wiz_delim", "auto"))
        self.dec = QCheckBox("decimal comma")
        self.dec.setChecked(st.value("wiz_dec", False, type=bool))
        self.fscale = QComboBox()
        self.fscale.addItems(["Hz", "kHz", "MHz"])
        self.zscale = QComboBox()
        self.zscale.addItems(["Ω", "kΩ", "MΩ"])
        for lab, w in (("Skip lines", self.skip), ("Separator", self.delim), ("", self.dec),
                       ("Frequency in", self.fscale), ("Impedance in", self.zscale)):
            if lab:
                form.addWidget(QLabel(lab))
            form.addWidget(w)
        form.addStretch(1)
        v.addLayout(form)
        self.raw = QPlainTextEdit()
        self.raw.setReadOnly(True)
        self.raw.setMaximumHeight(150)
        self.raw.setStyleSheet("font-family: Consolas, 'DejaVu Sans Mono', monospace;")
        try:
            lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()[:40]
        except OSError:
            lines = []
        self.raw.setPlainText("\n".join(f"{i:>3}: {l}" for i, l in enumerate(lines)))
        v.addWidget(QLabel("<b>File</b> (line numbers start at 0)"))
        v.addWidget(self.raw)
        self.table = QTableWidget()
        self.table.verticalHeader().setVisible(True)
        v.addWidget(QLabel("<b>Preview</b>"))
        v.addWidget(self.table, 1)
        self.status = QLabel()
        self.status.setProperty("role", "hint")
        v.addWidget(self.status)
        v.addWidget(_buttons(self, "Import"))
        self.roles = {}
        saved = st.value("wiz_roles", "")
        if saved:
            try:
                self.roles = {int(k): r for k, r in json.loads(saved).items()}
            except (ValueError, TypeError):
                self.roles = {}
        for w in (self.skip,):
            w.valueChanged.connect(self.update_preview)
        self.delim.currentIndexChanged.connect(self.update_preview)
        self.dec.toggled.connect(self.update_preview)
        self.fscale.currentIndexChanged.connect(self._check)
        self.zscale.currentIndexChanged.connect(self._check)
        self.update_preview()

    def update_preview(self, *_):
        rows = preview_table(self.path, self.skip.value(), self.delim.currentText(),
                             self.dec.isChecked(), 25)
        ncol = max((len(r) for r in rows), default=0)
        self.table.clear()
        self.table.setColumnCount(ncol)
        self.table.setRowCount(len(rows) + 1)
        self.table.setVerticalHeaderLabels(["Role"] + [str(i) for i in range(len(rows))])
        self.combos = []
        guess = self._guess(rows, ncol)
        head = " ".join(" ".join(r) for r in rows[:5] if any(c and not _isnum(c) for c in r))
        h = head.lower().replace(" ", "").replace("ω", "ohm")
        if "khz" in h:
            self.fscale.setCurrentText("kHz")
        elif "mhz" in h:
            self.fscale.setCurrentText("MHz")
        if "kohm" in h:
            self.zscale.setCurrentText("kΩ")
        elif "mohm" in h and "mohm" not in h.replace("mohm", "", 0):
            self.zscale.setCurrentText("MΩ")
        for j in range(ncol):
            cb = QComboBox()
            cb.addItems(ROLES)
            cb.setCurrentText(self.roles.get(j, guess.get(j, "ignore")))
            cb.currentIndexChanged.connect(self._check)
            self.table.setCellWidget(0, j, cb)
            self.combos.append(cb)
        for i, r in enumerate(rows):
            for j, c in enumerate(r):
                self.table.setItem(i + 1, j, readonly_item(c))
        self.table.resizeColumnsToContents()
        self._check()

    @staticmethod
    def _guess(rows, ncol):
        """Guess roles from a header row (if any) in the preview."""
        from ..readers import _detect

        for r in rows[:5]:
            if any(c and not _isnum(c) for c in r) and len(r) == ncol:
                try:
                    d = _detect(r)[0]
                except Exception:  # noqa: BLE001
                    return {}
                m = {}
                for key, role in (("f", "frequency"), ("re", "Z′"), ("im", "Z″"),
                                  ("mod", "|Z|"), ("ph", "phase (°)")):
                    if d.get(key) is not None:
                        m[d[key]] = role
                if d.get("im") is not None and r[d["im"]].strip().startswith("-"):
                    m[d["im"]] = "−Z″"
                return m
        return {}

    def _roles(self):
        return {j: cb.currentText() for j, cb in enumerate(self.combos)}

    def _check(self, *_):
        try:
            sp = self._read()
            self.status.setText(f"OK: {len(sp)} spectrum/spectra, {sum(s.f.size for s in sp)} "
                                f"points, {sp[0].f.min():.3g}–{sp[0].f.max():.3g} Hz")
            self.status.setProperty("role", "hint")
        except Exception as exc:  # noqa: BLE001
            self.status.setText(str(exc))
            self.status.setProperty("role", "error")
        self.status.style().polish(self.status)

    def _read(self):
        fs = {"Hz": 1, "kHz": 1e3, "MHz": 1e6}[self.fscale.currentText()]
        zs = {"Ω": 1, "kΩ": 1e3, "MΩ": 1e6}[self.zscale.currentText()]
        return read_with_layout(self.path, self.skip.value(), self.delim.currentText(),
                                self.dec.isChecked(), self._roles(), fs, zs)

    def accept(self):
        try:
            self.result_spectra = self._read()
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Import wizard", str(exc))
            return
        st = QSettings("OpenEIS", "OpenEIS")
        st.setValue("wiz_skip", self.skip.value())
        st.setValue("wiz_delim", self.delim.currentText())
        st.setValue("wiz_dec", self.dec.isChecked())
        st.setValue("wiz_roles", json.dumps({str(k): v for k, v in self._roles().items()}))
        super().accept()


def _isnum(s):
    try:
        float(s)
        return True
    except ValueError:
        return False


# ======================================================================= metadata

class MetadataDialog(QDialog):
    """Edit temperature and user variables (composition, sintering T, bias, time...)."""

    def __init__(self, parent, spectra, variables):
        super().__init__(parent)
        self.setWindowTitle("Spectrum metadata")
        self.resize(900, 520)
        self.spectra = spectra
        self.vars = list(variables) or []
        v = QVBoxLayout(self)
        v.addWidget(hint("Variables describe each spectrum: temperature, composition x, "
                         "sintering temperature, bias, ageing time… They can be plotted against "
                         "the fit results (Fit Results ▸ Result preview) and used as the third "
                         "axis of the 3D overlay. Numbers are stored as numbers, anything else "
                         "as text. Paste columns from Excel with Ctrl+V."))
        row = QHBoxLayout()
        b_add = QPushButton("Add variable…")
        b_add.clicked.connect(self.add_var)
        b_del = QPushButton("Remove variable…")
        b_del.clicked.connect(self.del_var)
        b_name = QPushButton("Fill from names…")
        b_name.setToolTip("Regular expression with one group, e.g.  x(\\d+\\.?\\d*)  or  "
                          "_(\\d+)h")
        b_name.clicked.connect(self.from_names)
        for b in (b_add, b_del, b_name):
            row.addWidget(b)
        row.addStretch(1)
        v.addLayout(row)
        self.table = QTableWidget()
        self.table.verticalHeader().setVisible(False)
        v.addWidget(self.table, 1)
        v.addWidget(_buttons(self, "Apply"))
        self.fill()

    def fill(self):
        cols = ["Spectrum", "T / °C"] + self.vars + ["File", "Other metadata"]
        self.table.setColumnCount(len(cols))
        self.table.setHorizontalHeaderLabels(cols)
        self.table.setRowCount(len(self.spectra))
        for i, s in enumerate(self.spectra):
            self.table.setItem(i, 0, readonly_item(s.name))
            self.table.setItem(i, 1, QTableWidgetItem("" if s.T_C is None else f"{s.T_C:g}"))
            for j, k in enumerate(self.vars):
                val = s.meta.get("vars", {}).get(k, "")
                self.table.setItem(i, 2 + j, QTableWidgetItem("" if val is None else str(val)))
            self.table.setItem(i, 2 + len(self.vars),
                               readonly_item(Path(s.meta.get("source_file", "")).name))
            other = ", ".join(f"{k}={v}" for k, v in s.meta.items()
                              if k not in ("vars", "source_file", "source_dir", "columns")
                              and isinstance(v, (str, int, float)) and str(v))
            self.table.setItem(i, 3 + len(self.vars), readonly_item(other[:200]))
        self.table.resizeColumnsToContents()

    def _collect(self):
        """Keep edits when columns are added or removed."""
        for i, s in enumerate(self.spectra):
            t = self.table.item(i, 1)
            if t is not None:
                s._pending_T = parse_float(t.text())
            pend = {}
            for j, k in enumerate(self.vars):
                it = self.table.item(i, 2 + j)
                pend[k] = it.text().strip() if it else ""
            s._pending_vars = pend

    def add_var(self):
        name, ok = QInputDialog.getText(self, "Add variable", "Name (e.g. x, sintering_C, "
                                        "bias, time_h)")
        if ok and name.strip() and name.strip() not in self.vars:
            self._collect()
            self.vars.append(name.strip())
            self._restore()

    def del_var(self):
        if not self.vars:
            return
        name, ok = QInputDialog.getItem(self, "Remove variable", "Variable", self.vars, 0, False)
        if ok:
            self._collect()
            self.vars.remove(name)
            for s in self.spectra:
                s._pending_vars.pop(name, None)
                s.meta.get("vars", {}).pop(name, None)
            self._restore()

    def _restore(self):
        self.fill()
        for i, s in enumerate(self.spectra):
            if getattr(s, "_pending_T", None) is not None:
                self.table.item(i, 1).setText(f"{s._pending_T:g}")
            for j, k in enumerate(self.vars):
                val = getattr(s, "_pending_vars", {}).get(k)
                if val:
                    self.table.item(i, 2 + j).setText(val)

    def from_names(self):
        import re

        if not self.vars:
            QMessageBox.information(self, "Metadata", "Add a variable first.")
            return
        name, ok = QInputDialog.getItem(self, "Fill from names", "Variable", self.vars, 0, False)
        if not ok:
            return
        pat, ok = QInputDialog.getText(self, "Fill from names",
                                       "Regular expression with one group (the value):",
                                       text=r"_(\d+\.?\d*)")
        if not ok:
            return
        try:
            rx = re.compile(pat)
        except re.error as exc:
            QMessageBox.warning(self, "Metadata", str(exc))
            return
        j = 2 + self.vars.index(name)
        n = 0
        for i, s in enumerate(self.spectra):
            m = rx.search(s.name)
            if m:
                self.table.item(i, j).setText(m.group(1) if m.groups() else m.group(0))
                n += 1
        QMessageBox.information(self, "Metadata", f"{n} of {len(self.spectra)} names matched.")

    def keyPressEvent(self, e):
        from PySide6.QtGui import QKeySequence
        from PySide6.QtWidgets import QApplication

        if e.matches(QKeySequence.Paste):
            text = QApplication.clipboard().text()
            r0, c0 = self.table.currentRow(), self.table.currentColumn()
            for i, line in enumerate(text.splitlines()):
                for j, cell in enumerate(line.split("\t")):
                    it = self.table.item(r0 + i, c0 + j)
                    if it is not None and it.flags() & Qt.ItemIsEditable:
                        it.setText(cell.strip())
            return
        super().keyPressEvent(e)

    def accept(self):
        for i, s in enumerate(self.spectra):
            s.T_C = parse_float(self.table.item(i, 1).text())
            vars_ = {}
            for j, k in enumerate(self.vars):
                txt = self.table.item(i, 2 + j).text().strip()
                if txt == "":
                    continue
                v = parse_float(txt)
                vars_[k] = v if v is not None else txt
            s.meta["vars"] = vars_
            for a in ("_pending_T", "_pending_vars"):
                if hasattr(s, a):
                    delattr(s, a)
        super().accept()


# ======================================================================= raw data

class RawDataDialog(QDialog):
    """Edit the measured values of one spectrum; rows can be deleted."""

    def __init__(self, parent, spectrum):
        super().__init__(parent)
        self.s = spectrum
        self.setWindowTitle(f"Edit raw data – {spectrum.name}")
        self.resize(640, 640)
        v = QVBoxLayout(self)
        v.addWidget(hint("Changes replace the measured values of this spectrum (Ctrl+Z does "
                         "not undo them; make a copy first if unsure). Untick 'active' to mask "
                         "a point without deleting it."))
        row = QHBoxLayout()
        b_copy = QPushButton("Work on a copy")
        b_copy.setCheckable(True)
        b_copy.setChecked(True)
        self.copy_btn = b_copy
        b_del = QPushButton("Delete selected rows")
        b_del.clicked.connect(self.delete_rows)
        row.addWidget(b_copy)
        row.addWidget(b_del)
        row.addStretch(1)
        v.addLayout(row)
        self.table = QTableWidget(spectrum.f.size, 4)
        self.table.setHorizontalHeaderLabels(["f / Hz", "Z′ / Ω", "Z″ / Ω", "active"])
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        for i in range(spectrum.f.size):
            for j, val in enumerate((spectrum.f[i], spectrum.Z.real[i], spectrum.Z.imag[i])):
                self.table.setItem(i, j, QTableWidgetItem(f"{val:.8g}"))
            chk = QTableWidgetItem()
            chk.setFlags(Qt.ItemIsUserCheckable | Qt.ItemIsEnabled)
            chk.setCheckState(Qt.Checked if spectrum.mask[i] else Qt.Unchecked)
            self.table.setItem(i, 3, chk)
        v.addWidget(self.table, 1)
        v.addWidget(_buttons(self, "Apply"))
        self.out = None

    def delete_rows(self):
        rows = sorted({i.row() for i in self.table.selectedIndexes()}, reverse=True)
        for r in rows:
            self.table.removeRow(r)

    def accept(self):
        from ..readers import Spectrum

        f, re_, im, act = [], [], [], []
        for i in range(self.table.rowCount()):
            vals = [parse_float(self.table.item(i, j).text()) for j in range(3)]
            if any(x is None for x in vals) or vals[0] <= 0:
                QMessageBox.warning(self, "Raw data", f"Row {i + 1}: three numbers needed, "
                                    "frequency > 0")
                return
            f.append(vals[0])
            re_.append(vals[1])
            im.append(vals[2])
            act.append(self.table.item(i, 3).checkState() == Qt.Checked)
        if len(f) < 3:
            QMessageBox.warning(self, "Raw data", "Keep at least three points.")
            return
        meta = dict(self.s.meta)
        meta["edited"] = "raw data edited in OpenEIS"
        self.out = Spectrum(self.s.name + (" (edited)" if self.copy_btn.isChecked() else ""),
                            np.array(f), np.array(re_) + 1j * np.array(im), self.s.T_C, meta,
                            np.array(act, bool))
        super().accept()


# ======================================================================= influence

class InfluenceDialog(QDialog):
    """Each parameter changed by ±x %: how much the spectrum moves."""

    def __init__(self, parent, result, name=""):
        super().__init__(parent)
        self.r = result
        self.setWindowTitle(f"Parameter influence – {name}")
        self.resize(1100, 760)
        v = QVBoxLayout(self)
        row = QHBoxLayout()
        row.addWidget(QLabel("Change each parameter by ±"))
        self.rel = QSpinBox()
        self.rel.setRange(1, 90)
        self.rel.setValue(20)
        self.rel.setSuffix(" %")
        self.rel.valueChanged.connect(self.draw)
        row.addWidget(self.rel)
        self.kind = QComboBox()
        self.kind.addItems(["Nyquist", "|Z| vs f", "Phase vs f"])
        self.kind.currentIndexChanged.connect(self.draw)
        row.addWidget(self.kind)
        row.addStretch(1)
        v.addLayout(row)
        v.addWidget(hint("Orange: the fit. Grey: the parameter raised (dashed) and lowered "
                         "(dotted). 'Effect' is the mean change of |Z| divided by the noise "
                         "in the residuals: below ~1 the data cannot determine the parameter. "
                         "Exponents (n, a, b) move by ±x/4 absolute."))
        self.canvas = PlotCanvas(self, (11, 7))
        v.addWidget(self.canvas, 1)
        bb = QDialogButtonBox(QDialogButtonBox.Close)
        bb.rejected.connect(self.reject)
        v.addWidget(bb)
        self.draw()

    def draw(self, *_):
        from ..analysis import influence

        res = influence(self.r, self.rel.value() / 100,
                        np.logspace(np.log10(self.r.f.max()), np.log10(self.r.f.min()), 200))
        n = len(res)
        ncol = 3 if n > 4 else 2
        nrow = int(np.ceil(n / ncol))
        fig = self.canvas.fig
        fig.clear()
        kind = self.kind.currentText()
        Zd = self.r.Z
        Z0 = self.r.circuit.impedance(self.r.params, res[0]["f"])
        for k, d in enumerate(res):
            ax = fig.add_subplot(nrow, ncol, k + 1)
            f = d["f"]

            def xy(Z, ff):
                if kind == "Nyquist":
                    return Z.real, -Z.imag
                if kind == "|Z| vs f":
                    return ff, np.abs(Z)
                return ff, -np.angle(Z, deg=True)

            ax.plot(*xy(Zd, self.r.f), "o", ms=2.5, color=P.BLUE, alpha=.6)
            ax.plot(*xy(Z0, f), "-", color=P.ORANGE, lw=1.4)
            ax.plot(*xy(d["Z_plus"], f), "--", color=P.INK2, lw=1)
            ax.plot(*xy(d["Z_minus"], f), ":", color=P.INK2, lw=1.2)
            if kind != "Nyquist":
                ax.set_xscale("log")
                if kind == "|Z| vs f":
                    ax.set_yscale("log")
            else:
                from .panels import zoom_to_arcs

                zoom_to_arcs(ax, Zd)
            ax.locator_params(nbins=4)
            ax.ticklabel_format(style="sci", scilimits=(-3, 4), axis="both") \
                if kind == "Nyquist" else None
            col = P.RED if d["effect"] < 1 else P.INK
            ax.set_title(f"{d['name']} = {d['value']:.3g}   effect {d['effect']:.1f}"
                         + ("  (fixed)" if d["fixed"] else ""), fontsize=8, loc="left",
                         color=col)
            ax.tick_params(labelsize=6.5)
        self.canvas.draw()


# ======================================================================= graph style

STYLE_DIR = Path.home() / "OpenEIS" / "styles"


class StyleDialog(QDialog):
    """Graph template: fonts, sizes, colours; saved as JSON templates."""

    def __init__(self, parent):
        super().__init__(parent)
        self.setWindowTitle("Graph style")
        self.resize(420, 380)
        g = dict(P.GRAPH)
        v = QVBoxLayout(self)
        form = QFormLayout()
        self.font = QFontComboBox()
        self.use_font = QCheckBox("use")
        self.use_font.setChecked(bool(g["font"]))
        if g["font"]:
            from PySide6.QtGui import QFont

            self.font.setCurrentFont(QFont(g["font"]))
        row = QHBoxLayout()
        row.addWidget(self.font, 1)
        row.addWidget(self.use_font)
        form.addRow("Font", row)
        self.fs = QDoubleSpinBox()
        self.fs.setRange(6, 24)
        self.fs.setValue(g["font_size"])
        form.addRow("Font size", self.fs)
        self.ms = QDoubleSpinBox()
        self.ms.setRange(1, 15)
        self.ms.setValue(g["marker_size"])
        form.addRow("Marker size", self.ms)
        self.lw = QDoubleSpinBox()
        self.lw.setRange(0.3, 6)
        self.lw.setValue(g["line_width"])
        form.addRow("Fit line width", self.lw)
        self.grid = QCheckBox()
        self.grid.setChecked(g["grid"])
        form.addRow("Grid", self.grid)
        self.ticks = QCheckBox()
        self.ticks.setChecked(g["ticks_in"])
        form.addRow("Ticks inside", self.ticks)
        self.cdata = QPushButton(g["data_color"] or "theme default")
        self.cfit = QPushButton(g["fit_color"] or "theme default")
        self._cdata, self._cfit = g["data_color"], g["fit_color"]
        self.cdata.clicked.connect(lambda: self._pick("data"))
        self.cfit.clicked.connect(lambda: self._pick("fit"))
        form.addRow("Data colour", self.cdata)
        form.addRow("Fit colour", self.cfit)
        v.addLayout(form)
        row = QHBoxLayout()
        b1 = QPushButton("Save template…")
        b1.clicked.connect(self.save)
        b2 = QPushButton("Load template…")
        b2.clicked.connect(self.load)
        b3 = QPushButton("Defaults")
        b3.clicked.connect(self.defaults)
        for b in (b1, b2, b3):
            row.addWidget(b)
        v.addLayout(row)
        v.addWidget(_buttons(self, "Apply"))

    def _pick(self, which):
        c = QColorDialog.getColor(parent=self)
        if c.isValid():
            if which == "data":
                self._cdata = c.name()
                self.cdata.setText(c.name())
            else:
                self._cfit = c.name()
                self.cfit.setText(c.name())

    def style(self):
        return {"font_size": self.fs.value(), "marker_size": self.ms.value(),
                "line_width": self.lw.value(), "grid": self.grid.isChecked(),
                "ticks_in": self.ticks.isChecked(), "data_color": self._cdata,
                "fit_color": self._cfit,
                "font": self.font.currentFont().family() if self.use_font.isChecked() else ""}

    def set_style(self, g):
        g = {**P.GRAPH_DEFAULT, **g}
        self.fs.setValue(g["font_size"])
        self.ms.setValue(g["marker_size"])
        self.lw.setValue(g["line_width"])
        self.grid.setChecked(g["grid"])
        self.ticks.setChecked(g["ticks_in"])
        self._cdata, self._cfit = g["data_color"], g["fit_color"]
        self.cdata.setText(g["data_color"] or "theme default")
        self.cfit.setText(g["fit_color"] or "theme default")
        self.use_font.setChecked(bool(g["font"]))

    def defaults(self):
        self.set_style(P.GRAPH_DEFAULT)

    def save(self):
        STYLE_DIR.mkdir(parents=True, exist_ok=True)
        path, _ = QFileDialog.getSaveFileName(self, "Save graph template",
                                              str(STYLE_DIR / "my_style.json"), "JSON (*.json)")
        if path:
            Path(path).write_text(json.dumps(self.style(), indent=1), encoding="utf-8")

    def load(self):
        STYLE_DIR.mkdir(parents=True, exist_ok=True)
        path, _ = QFileDialog.getOpenFileName(self, "Load graph template", str(STYLE_DIR),
                                              "JSON (*.json)")
        if path:
            try:
                self.set_style(json.loads(Path(path).read_text(encoding="utf-8")))
            except (OSError, ValueError) as exc:
                QMessageBox.warning(self, "Graph style", str(exc))


# ======================================================================= fit wizard

class FitWizardDialog(QDialog):
    def __init__(self, parent, n_spectra, circuit):
        from ..wizard import SAMPLE_TYPES

        super().__init__(parent)
        self.setWindowTitle("Fit wizard")
        self.resize(560, 360)
        v = QVBoxLayout(self)
        v.addWidget(QLabel(f"<b>Automatic evaluation of {n_spectra} selected spectra</b>"))
        v.addWidget(hint("1. Clean the data: inductive points, range-switch artefacts, Lin-KK "
                         "outliers.  2. Choose the circuit by ranking the candidates for the "
                         "sample type on the middle spectrum of the series.  3. Fit every "
                         "spectrum sequentially.  4. Conductivities and Arrhenius plot, or "
                         "interfacial ASR for symmetric cells.  Each fit gets a report."))
        form = QFormLayout()
        self.kind = QComboBox()
        for k, (label, _) in SAMPLE_TYPES.items():
            self.kind.addItem(label, k)
        form.addRow("Sample", self.kind)
        self.model = QComboBox()
        self.model.addItems(["Choose automatically (model ranking)",
                             f"Use the current circuit: {circuit}"])
        form.addRow("Circuit", self.model)
        self.kk = QCheckBox("Remove Lin-KK outliers")
        self.kk.setChecked(True)
        form.addRow(self.kk)
        v.addLayout(form)
        v.addStretch(1)
        v.addWidget(_buttons(self, "Run"))


# ======================================================================= watch folder

class WatchDialog(QDialog):
    """Watch a folder: new spectra are imported, fitted and reported automatically."""

    def __init__(self, parent, win):
        super().__init__(parent)
        self.win = win
        self.setWindowTitle("Watch folder (automatic evaluation)")
        self.resize(640, 420)
        v = QVBoxLayout(self)
        v.addWidget(hint("While this is running, every new data file saved in the folder "
                         "(for example by the instrument at the end of each temperature step) "
                         "is imported and fitted with the current circuit, starting from the "
                         "last fit, and its report and CSV files are written. The window can be "
                         "closed; watching continues until you press Stop."))
        row = QHBoxLayout()
        self.folder = QLineEdit(win.settings.value("watch_dir", ""))
        b = QPushButton("Folder…")
        b.clicked.connect(self.pick)
        row.addWidget(self.folder, 1)
        row.addWidget(b)
        v.addLayout(row)
        form = QFormLayout()
        self.every = QSpinBox()
        self.every.setRange(2, 600)
        self.every.setValue(10)
        self.every.setSuffix(" s")
        form.addRow("Check every", self.every)
        self.fitchk = QCheckBox("Fit new spectra with the current circuit")
        self.fitchk.setChecked(True)
        form.addRow(self.fitchk)
        v.addLayout(form)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        v.addWidget(self.log, 1)
        row = QHBoxLayout()
        self.start = QPushButton("Start")
        self.stop = QPushButton("Stop")
        self.start.clicked.connect(self.begin)
        self.stop.clicked.connect(self.end)
        row.addWidget(self.start)
        row.addWidget(self.stop)
        row.addStretch(1)
        close = QPushButton("Close")
        close.clicked.connect(self.hide)
        row.addWidget(close)
        v.addLayout(row)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.poll)
        self.seen = set()
        self._update()

    def pick(self):
        d = QFileDialog.getExistingDirectory(self, "Folder to watch", self.folder.text())
        if d:
            self.folder.setText(d)

    def _update(self):
        on = self.timer.isActive()
        self.start.setEnabled(not on)
        self.stop.setEnabled(on)

    def begin(self):
        from ..readers import SUPPORTED

        d = Path(self.folder.text())
        if not d.is_dir():
            QMessageBox.warning(self, "Watch folder", "Choose an existing folder.")
            return
        self.win.settings.setValue("watch_dir", str(d))
        self.seen = {p for p in d.iterdir() if p.suffix.lower() in SUPPORTED}
        self.log.appendPlainText(f"Watching {d} ({len(self.seen)} existing files skipped)")
        self.timer.start(self.every.value() * 1000)
        self._update()
        self.win.statusBar().showMessage(f"Watching {d}", 5000)

    def end(self):
        self.timer.stop()
        self.log.appendPlainText("Stopped")
        self._update()

    def poll(self):
        import time

        from ..readers import SUPPORTED

        d = Path(self.folder.text())
        if not d.is_dir():
            return
        new = [p for p in sorted(d.iterdir()) if p.suffix.lower() in SUPPORTED
               and p not in self.seen and p.is_file()
               and time.time() - p.stat().st_mtime > 3]     # finished writing
        for p in new:
            self.seen.add(p)
            n0 = len(self.win.project.spectra)
            self.win.load_paths([str(p)])
            added = self.win.project.spectra[n0:]
            self.log.appendPlainText(f"{p.name}: {len(added)} spectrum/spectra imported")
            if added and self.fitchk.isChecked():
                self.win.auto_fit_new(added)


# ======================================================================= plugins

class PluginsDialog(QDialog):
    def __init__(self, parent):
        from .. import plugins

        super().__init__(parent)
        self.setWindowTitle("Plugins")
        self.resize(640, 420)
        v = QVBoxLayout(self)
        v.addWidget(hint(f"Python files in {plugins.plugin_dir()} are loaded at start-up. A "
                         "plugin can add file readers and circuit elements; see "
                         "example_plugin.py.txt in that folder. Restart OpenEIS after adding "
                         "a plugin."))
        lst = QPlainTextEdit()
        lst.setReadOnly(True)
        lines = []
        for d in plugins.LOADED:
            lines.append(f"{'✓' if d['ok'] else '✗'} {Path(d['file']).name}")
            if d["readers"]:
                lines.append("    readers: " + ", ".join(d["readers"]))
            if d["elements"]:
                lines.append("    elements: " + ", ".join(d["elements"]))
            if d["error"]:
                lines.append("    " + d["error"].strip().splitlines()[-1])
        lst.setPlainText("\n".join(lines) or "No plugins loaded.")
        v.addWidget(lst, 1)
        row = QHBoxLayout()
        b = QPushButton("Open plugin folder")
        b.clicked.connect(self.open_folder)
        row.addWidget(b)
        row.addStretch(1)
        bb = QDialogButtonBox(QDialogButtonBox.Close)
        bb.rejected.connect(self.reject)
        row.addWidget(bb)
        v.addLayout(row)

    @staticmethod
    def open_folder():
        from PySide6.QtCore import QUrl
        from PySide6.QtGui import QDesktopServices

        from .. import plugins

        plugins.plugin_dir().mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(plugins.plugin_dir())))
