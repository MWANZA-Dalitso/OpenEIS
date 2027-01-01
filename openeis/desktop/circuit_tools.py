"""Dialogs for user circuits: save to "My circuits", manage/share them, build a
circuit by clicking, and define a new element from a formula."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QDialog,
                               QDialogButtonBox, QFileDialog, QFormLayout, QHBoxLayout,
                               QHeaderView, QLabel, QLineEdit, QListWidget, QListWidgetItem,
                               QMessageBox, QPushButton, QTableWidget, QTableWidgetItem,
                               QVBoxLayout)

from .. import plotting as P
from .. import user_lib
from ..circuits import ELEMENT_HELP, ELEMENTS, Circuit, CircuitError
from ..schematic import draw_circuit
from .common import PlotCanvas

CATEGORIES = ["My circuits", "Solid electrolyte", "MIEC", "Battery electrode", "Corrosion",
              "Coatings", "Fuel cell", "Supercapacitor", "Biosensor", "Other"]


def _schematic(canvas, text, err_label=None):
    canvas.fig.clear()
    ax = canvas.fig.add_subplot(111)
    try:
        draw_circuit(ax, Circuit(text))
        if err_label is not None:
            err_label.setText("")
        ok = True
    except CircuitError as exc:
        ax.axis("off")
        if err_label is not None:
            err_label.setText(str(exc))
        ok = False
    canvas.draw()
    return ok


# =================================================================== save
class SaveCircuitDialog(QDialog):
    def __init__(self, parent, circuit: str, values: dict, fixed: set):
        super().__init__(parent)
        self.setWindowTitle("Save to My circuits")
        self.circuit, self.values, self.fixed = circuit, values, fixed
        lay = QFormLayout(self)
        self.name = QLineEdit()
        self.name.setPlaceholderText("e.g. Randles with finite Warburg")
        self.cat = QComboBox()
        self.cat.setEditable(True)
        self.cat.addItems(CATEGORIES)
        self.desc = QLineEdit()
        self.desc.setPlaceholderText("What it models, when to use it")
        self.keep = QCheckBox("Save the table values as starting values")
        n_val = sum(v is not None for v in values.values())
        self.keep.setChecked(n_val > 0)
        self.keep.setEnabled(n_val > 0)
        lay.addRow("Circuit", QLabel(f"<code>{Circuit(circuit).paper}</code>"))
        lay.addRow("Name", self.name)
        lay.addRow("Category", self.cat)
        lay.addRow("Description", self.desc)
        lay.addRow("", self.keep)
        bb = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.save)
        bb.rejected.connect(self.reject)
        lay.addRow(bb)

    def save(self):
        try:
            self.entry = user_lib.add_circuit(
                self.name.text(), self.circuit, self.cat.currentText(), self.desc.text(),
                self.values if self.keep.isChecked() else None,
                self.fixed if self.keep.isChecked() else None)
        except (ValueError, CircuitError) as exc:
            QMessageBox.warning(self, "Save circuit", str(exc))
            return
        self.accept()


# =================================================================== manage
class MyCircuitsDialog(QDialog):
    """List, use, delete, export and import the user's circuits and elements."""

    def __init__(self, parent):
        super().__init__(parent)
        self.setWindowTitle("My circuits")
        self.resize(760, 480)
        self.chosen = None
        lay = QVBoxLayout(self)
        where = QLabel(f"Saved in <code>{user_lib.PATH}</code> (local, not OneDrive). "
                       "Export to share with colleagues; Import to add theirs.")
        where.setWordWrap(True)
        where.setMinimumWidth(100)
        lay.addWidget(where)
        row = QHBoxLayout()
        self.list = QListWidget()
        self.list.currentRowChanged.connect(self._show)
        self.list.itemDoubleClicked.connect(lambda _: self.use())
        row.addWidget(self.list, 2)
        side = QVBoxLayout()
        self.info = QLabel()
        self.info.setWordWrap(True)
        self.info.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.schem = PlotCanvas(self, (4, 1.4), toolbar=False)
        self.schem.setMinimumHeight(120)
        side.addWidget(self.info)
        side.addWidget(self.schem, 1)
        row.addLayout(side, 3)
        lay.addLayout(row, 1)
        btns = QHBoxLayout()
        for text, slot in (("Use this circuit", self.use), ("Delete", self.delete),
                           ("Export…", self.export), ("Import…", self.import_)):
            b = QPushButton(text)
            b.clicked.connect(slot)
            btns.addWidget(b)
            if text.startswith("Use"):
                b.setObjectName("Dark")
                b.setDefault(True)
        btns.addStretch(1)
        close = QPushButton("Close")
        close.clicked.connect(self.reject)
        btns.addWidget(close)
        lay.addLayout(btns)
        self.fill()

    def fill(self):
        self.list.clear()
        self.items = []
        for c in sorted(user_lib.circuits(), key=lambda e: (e["category"], e["name"])):
            it = QListWidgetItem(f"{c['name']}   ·   {c['category']}")
            self.list.addItem(it)
            self.items.append(("circuit", c))
        for e in user_lib.load()["elements"]:
            it = QListWidgetItem(f"Element {e['kind']}   ·   custom element")
            self.list.addItem(it)
            self.items.append(("element", e))
        if not self.items:
            self.info.setText("Nothing saved yet. In Circuit fit, type or build a circuit "
                              "and click “Save to My circuits”.")
        else:
            self.list.setCurrentRow(0)

    def _show(self, i):
        if i < 0 or i >= len(self.items):
            return
        kind, e = self.items[i]
        if kind == "circuit":
            sv = ", ".join(f"{k} = {v:.3g}" for k, v in e.get("start", {}).items())
            try:
                shown = Circuit(e["circuit"]).paper
            except CircuitError:
                shown = e["circuit"]
            self.info.setText(f"<b>{e['name']}</b><br><code>{shown}</code><br>"
                              f"{e.get('description', '')}"
                              + (f"<br><small>Start: {sv}</small>" if sv else ""))
            _schematic(self.schem, e["circuit"])
        else:
            pars = ", ".join(f"{p} [{u}]" for p, u in zip(e["params"], e["units"]))
            self.info.setText(f"<b>Element {e['kind']}</b> ({pars})<br>"
                              f"<code>Z = {e['formula']}</code><br>{e.get('help', '')}<br>"
                              f"<small>Use it as {e['kind']}1, {e['kind']}2 … in a circuit.</small>")
            self.schem.fig.clear()
            self.schem.draw()

    def use(self):
        i = self.list.currentRow()
        if i < 0 or self.items[i][0] != "circuit":
            return
        self.chosen = self.items[i][1]
        self.accept()

    def delete(self):
        i = self.list.currentRow()
        if i < 0:
            return
        kind, e = self.items[i]
        name = e["name"] if kind == "circuit" else e["kind"]
        if QMessageBox.question(self, "Delete", f"Delete {name} from My circuits?") \
                != QMessageBox.Yes:
            return
        if kind == "circuit":
            user_lib.remove_circuit(name)
        else:
            user_lib.remove_element(name)
        self.fill()

    def export(self):
        path, _ = QFileDialog.getSaveFileName(self, "Export My circuits",
                                              "my_circuits.openeis.json", "OpenEIS library (*.json)")
        if path:
            if "onedrive" in path.lower():
                QMessageBox.information(self, "Export", "Choose a folder outside OneDrive.")
                return
            user_lib.export_to(path)

    def import_(self):
        path, _ = QFileDialog.getOpenFileName(self, "Import circuits", "",
                                              "OpenEIS library (*.json)")
        if not path:
            return
        try:
            n_c, n_e, errs = user_lib.import_from(path)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "Import", f"Could not read the file: {exc}")
            return
        msg = f"Imported {n_c} circuits and {n_e} elements."
        if errs:
            msg += "\n\nSkipped:\n" + "\n".join(errs[:15])
        QMessageBox.information(self, "Import", msg)
        self.fill()


# =================================================================== builder
class BuilderDialog(QDialog):
    """Build a circuit as a chain of blocks in series. A block is one element or
    a parallel group whose branches are series chains (e.g. R1 ∥ CPE1, or
    CPE1 ∥ (R1-W1) for a Randles cell). Labels are numbered automatically."""

    def __init__(self, parent, start_text=""):
        super().__init__(parent)
        self.setWindowTitle("Circuit builder")
        self.resize(820, 560)
        self.blocks: list[list[list[str]]] = []     # block -> branches -> elements
        self.result = None
        lay = QVBoxLayout(self)
        lay.addWidget(QLabel("1. Pick an element.  2. Add it in series, or start a parallel "
                             "block and add branches.  The text and drawing update live."))
        row = QHBoxLayout()
        self.kind = QComboBox()
        for k in ELEMENTS:
            self.kind.addItem(f"{k}  —  {ELEMENT_HELP.get(k, '')}"[:70], k)
        row.addWidget(QLabel("Element"))
        row.addWidget(self.kind, 1)
        lay.addLayout(row)
        row = QHBoxLayout()
        for text, slot, tip in (
                ("+ In series", self.add_series, "Add the element after the last block"),
                ("+ New parallel block", self.add_parallel,
                 "Start a parallel block with the element as its first branch"),
                ("+ Parallel branch", self.add_branch,
                 "Add the element as another branch of the last parallel block"),
                ("+ In series inside last branch", self.add_in_branch,
                 "e.g. R1 then W1 gives the branch R1-W1 (Randles)"),
                ("Undo", self.undo, "Remove the last thing added"),
                ("Clear", self.clear, "")):
            b = QPushButton(text)
            b.setToolTip(tip)
            b.clicked.connect(slot)
            row.addWidget(b)
        lay.addLayout(row)
        self.text = QLineEdit(start_text)
        self.text.setPlaceholderText("The circuit text appears here; you can also edit it")
        self.text.textChanged.connect(self._draw)
        lay.addWidget(self.text)
        self.err = QLabel("")
        self.err.setProperty("role", "error")
        lay.addWidget(self.err)
        self.canvas = PlotCanvas(self, (7, 2.4), toolbar=False)
        lay.addWidget(self.canvas, 1)
        self.history: list = []
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.button(QDialogButtonBox.Ok).setText("Use this circuit")
        bb.accepted.connect(self.ok)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)
        self._draw()

    # labels: next free number per element type, counting the whole circuit
    def _label(self, k):
        used = [e for b in self.blocks for br in b for e in br]
        n = 0 if k == "R" and not any(u.startswith("R") and u[1:].isdigit() for u in used) else 1
        while f"{k}{n}" in used:
            n += 1
        return f"{k}{n}"

    def _push(self):
        import copy

        self.history.append(copy.deepcopy(self.blocks))

    def add_series(self):
        self._push()
        self.blocks.append([[self._label(self.kind.currentData())]])
        self._render()

    def add_parallel(self):
        self._push()
        self.blocks.append([[self._label(self.kind.currentData())]])   # first branch
        self._render()

    def add_branch(self):
        if not self.blocks:
            return self.add_parallel()
        self._push()
        self.blocks[-1].append([self._label(self.kind.currentData())])
        self._render()

    def add_in_branch(self):
        if not self.blocks:
            return self.add_series()
        self._push()
        self.blocks[-1][-1].append(self._label(self.kind.currentData()))
        self._render()

    def undo(self):
        if self.history:
            self.blocks = self.history.pop()
            self._render()

    def clear(self):
        self._push()
        self.blocks = []
        self._render()

    def _render(self):
        parts = []
        for b in self.blocks:
            br = ["-".join(x) for x in b if x]
            parts.append(br[0] if len(br) == 1 else "p(" + ",".join(br) + ")")
        txt = "-".join(parts)
        try:
            txt = Circuit(txt).paper if txt else ""
        except CircuitError:
            pass
        self.text.setText(txt)

    def _draw(self):
        t = self.text.text().strip()
        if not t:
            self.canvas.fig.clear()
            self.canvas.draw()
            self.err.setText("")
            return
        _schematic(self.canvas, t, self.err)

    def ok(self):
        try:
            self.result = Circuit(self.text.text()).string
        except CircuitError as exc:
            QMessageBox.warning(self, "Circuit builder", str(exc))
            return
        self.accept()


# =================================================================== element
class ElementDialog(QDialog):
    """Define a new circuit element from a formula of ω (w), j and its parameters."""

    EXAMPLE = ("Jm", [("R", "Ohm", "R"), ("tau", "s", "tau"), ("n", "", "n")],
               "R / (1 + (j*w*tau)**n)")

    def __init__(self, parent):
        super().__init__(parent)
        self.setWindowTitle("New circuit element")
        self.resize(760, 620)
        lay = QVBoxLayout(self)
        lay.addWidget(QLabel(
            "Write Z as a formula of <b>w</b> (angular frequency, rad/s), <b>j</b> and the "
            "parameters. Allowed: + − × ÷ ** (or ^), sqrt, exp, log, tanh, sinh, cosh, coth, pi. "
            "Click Test to see the spectrum with typical values before saving."))
        form = QFormLayout()
        self.kind = QLineEdit(self.EXAMPLE[0])
        self.kind.setToolTip("Letters, starting with a capital. Used as Jm1, Jm2 … in circuits.")
        form.addRow("Element type", self.kind)
        lay.addLayout(form)
        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["Parameter", "Unit", "Kind (for bounds)"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        for p in self.EXAMPLE[1]:
            self._add_row(*p)
        lay.addWidget(self.table)
        row = QHBoxLayout()
        b = QPushButton("+ Parameter")
        b.clicked.connect(lambda: self._add_row("", "", "R"))
        row.addWidget(b)
        b = QPushButton("− Remove selected")
        b.clicked.connect(lambda: self.table.removeRow(self.table.currentRow()))
        row.addWidget(b)
        row.addStretch(1)
        lay.addLayout(row)
        form = QFormLayout()
        self.formula = QLineEdit(self.EXAMPLE[2])
        form.addRow("Z =", self.formula)
        self.help = QLineEdit()
        self.help.setPlaceholderText("Short description, e.g. chemical capacitance branch "
                                     "(Jamnik–Maier)")
        form.addRow("Description", self.help)
        self.tau = QCheckBox("First two parameters are R and τ (gives C_eff and peak frequency)")
        form.addRow("", self.tau)
        lay.addLayout(form)
        self.msg = QLabel("")
        self.msg.setWordWrap(True)
        lay.addWidget(self.msg)
        self.canvas = PlotCanvas(self, (6, 2.6), toolbar=False)
        lay.addWidget(self.canvas, 1)
        bb = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        bt = bb.addButton("Test", QDialogButtonBox.ActionRole)
        bt.clicked.connect(self.test)
        bb.accepted.connect(self.save)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)

    def _add_row(self, name, unit, kind):
        r = self.table.rowCount()
        self.table.insertRow(r)
        self.table.setItem(r, 0, QTableWidgetItem(name))
        self.table.setItem(r, 1, QTableWidgetItem(unit))
        cb = QComboBox()
        cb.addItems(user_lib.KINDS)
        cb.setCurrentText(kind)
        self.table.setCellWidget(r, 2, cb)

    def _spec(self):
        params, units, kinds = [], [], []
        for r in range(self.table.rowCount()):
            n = (self.table.item(r, 0).text() if self.table.item(r, 0) else "").strip()
            if not n:
                continue
            params.append(n)
            units.append(self.table.item(r, 1).text().strip() if self.table.item(r, 1) else "")
            kinds.append(self.table.cellWidget(r, 2).currentText())
        return self.kind.text().strip(), params, units, kinds, self.formula.text().strip()

    def test(self):
        kind, params, units, kinds, formula = self._spec()
        try:
            user_lib.validate_element(kind, params, units, kinds, formula)
            f = np.logspace(-2, 6, 80)
            Z = user_lib.test_element({"params": params, "kinds": kinds, "formula": formula}, f)
        except Exception as exc:  # noqa: BLE001
            self.msg.setText(f"<span style='color:#c0392b'>{exc}</span>")
            return False
        self.canvas.fig.clear()
        a1 = self.canvas.fig.add_subplot(121)
        a2 = self.canvas.fig.add_subplot(122)
        a1.plot(Z.real, -Z.imag, "o-", ms=3, color=P.BLUE)
        a1.set_xlabel("Z′ / Ω")
        a1.set_ylabel("−Z″ / Ω")
        a2.loglog(f, np.abs(Z), color=P.BLUE)
        a2.set_xlabel("f / Hz")
        a2.set_ylabel("|Z| / Ω")
        self.canvas.draw()
        self.msg.setText("Formula OK — typical values: R = 1 kΩ, C/Q = 1 nF, τ = 0.1 ms, "
                         "n = 0.8. Check that the shape is what you expect before saving.")
        return True

    def save(self):
        if not self.test():
            return
        kind, params, units, kinds, formula = self._spec()
        try:
            self.entry = user_lib.add_element(kind, params, units, kinds, formula,
                                              self.help.text(), self.tau.isChecked())
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "New element", str(exc))
            return
        self.accept()


# =================================================================== page
class CircuitsPage(MyCircuitsDialog):
    """Sidebar page "My circuits": the library shown inline, with buttons to
    build, save and define elements. "Use this circuit" opens Circuit fit."""

    def __init__(self, win):
        super().__init__(win.fitp)
        self.win = win
        self.setWindowFlags(Qt.Widget)
        lay = self.layout()
        top = QHBoxLayout()
        for text, slot, dark in (("+ Build a circuit", self.build, True),
                                 ("★ Save the current fit circuit", self.save_current, False),
                                 ("+ New element (formula)", self.new_element, False)):
            b = QPushButton(text)
            b.clicked.connect(slot)
            if dark:
                b.setObjectName("Dark")
            top.addWidget(b)
        top.addStretch(1)
        lay.insertLayout(0, top)
        hint = QLabel(
            "Or type any circuit in <b>Circuit fit ▸ Your circuit</b> the way papers write it, "
            "e.g. <code>R1+R2/Q1+R3/Q2+Q3</code> or <code>R1+Q1/(R2+W1)</code>: "
            "'+' in series, '/' in parallel, brackets to group, Q = CPE.")
        hint.setWordWrap(True)
        hint.setMinimumWidth(100)
        lay.insertWidget(1, hint)
        for b in self.findChildren(QPushButton):
            if b.text() == "Close":
                b.hide()

    def reject(self):          # Esc must not hide an embedded page
        pass

    def refresh(self):
        self.fill()

    def accept(self):          # "Use this circuit"
        if self.chosen is not None:
            fp = self.win.fitp
            self.win.go(fp)
            fp.use_my_circuit(self.chosen)
            self.chosen = None

    def build(self):
        dlg = BuilderDialog(self, "")
        if dlg.exec() and dlg.result:
            fp = self.win.fitp
            fp.set_circuit_text(dlg.result)
            if QMessageBox.question(self, "Circuit builder",
                                    f"{dlg.result}\n\nSave it to My circuits too?") \
                    == QMessageBox.Yes:
                fp.save_my_circuit()
            self.fill()

    def save_current(self):
        self.win.fitp.save_my_circuit()
        self.fill()

    def new_element(self):
        self.win.fitp.new_element()
        self.fill()


# =================================================================== fit window
class FitWindow(QDialog):
    """Floating fit window in the style of EC-Lab's Z Fit: circuit, parameter
    table (fit / value / unit / error), χ², and Calculate / Minimize / Auto /
    Copy. It drives the Circuit fit panel, so both always show the same values.
    It is non-modal: drag it anywhere while looking at the plots."""

    COLS = ["Param.", "Fit", "Value", "Unit", "Error %"]

    def __init__(self, fitp):
        super().__init__(fitp.win)
        self.fitp, self.win = fitp, fitp.win
        self.setWindowTitle("Z Fit — OpenEIS")
        self.setWindowFlags(Qt.Tool | Qt.WindowTitleHint | Qt.WindowCloseButtonHint)
        self.resize(420, 600)
        lay = QVBoxLayout(self)
        lay.addWidget(QLabel("<b>Equivalent circuit</b>  ('+' series, '/' parallel, Q = CPE)"))
        self.circ = QComboBox()
        self.circ.setEditable(True)
        self.circ.lineEdit().returnPressed.connect(self._apply_circuit)
        self.circ.activated.connect(lambda _: self._apply_circuit())
        lay.addWidget(self.circ)
        row = QHBoxLayout()
        for text, slot in (("Edit…", fitp.open_builder), ("Load…", fitp.open_my_circuits),
                           ("Save…", fitp.save_my_circuit)):
            b = QPushButton(text)
            b.clicked.connect(slot)
            row.addWidget(b)
        lay.addLayout(row)
        self.spec = QLabel()
        self.spec.setObjectName("Muted")
        lay.addWidget(self.spec)
        self.table = QTableWidget(0, len(self.COLS))
        self.table.setHorizontalHeaderLabels(self.COLS)
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(2, QHeaderView.Stretch)
        self.table.verticalHeader().setVisible(False)
        self.table.itemChanged.connect(self._edited)
        lay.addWidget(self.table, 1)
        grid = QFormLayout()
        self.chi = QLabel("—")
        self.pts = QLabel("—")
        self.status = QLabel("")
        self.status.setWordWrap(True)
        grid.addRow("Reduced χ²", self.chi)
        grid.addRow("Points", self.pts)
        lay.addLayout(grid)
        lay.addWidget(self.status)
        row = QHBoxLayout()
        for text, slot, tip in (
                ("Calculate", self.calculate, "Draw the model from these values (no fitting)"),
                ("Minimize", self.minimize, "Fit starting from these values"),
                ("Auto-fit", self.autofit, "Global search, then fit"),
                ("Copy", self.copy, "Copy the results as text (paste into Excel)"),
                ("Close", self.close, "")):
            b = QPushButton(text)
            b.setToolTip(tip)
            b.clicked.connect(slot)
            if text == "Minimize":
                b.setObjectName("Dark")
            row.addWidget(b)
        lay.addLayout(row)
        from PySide6.QtCore import QTimer
        self._sig = None
        self._timer = QTimer(self)
        self._timer.timeout.connect(self.sync)
        self._timer.start(400)
        self.sync(force=True)

    # ---------------------------------------------------------------- sync
    def _signature(self):
        t = self.fitp.table
        cells = tuple((t.item(i, 1).text() if t.item(i, 1) else "",
                       t.item(i, 5).text() if t.item(i, 5) else "",
                       t.item(i, 4).checkState() if t.item(i, 4) else 0)
                      for i in range(t.rowCount()))
        s = self.win.current()
        r = self.fitp._result(s) if s is not None else None
        return (self.fitp.circ.text(), s.name if s else None, cells,
                None if r is None else float(r.chi2))

    def sync(self, force=False):
        if not self.isVisible() and not force:
            return
        sig = self._signature()
        if sig == self._sig:
            return
        self._sig = sig
        fp, t = self.fitp, self.fitp.table
        if self.circ.currentText() != fp.circ.text():
            self.circ.blockSignals(True)
            self.circ.clear()
            self.circ.addItem(fp.circ.text())
            for e in user_lib.circuits():
                try:
                    self.circ.addItem(Circuit(e["circuit"]).paper)
                except CircuitError:
                    pass
            for v in __import__("openeis.circuits", fromlist=["PRESETS"]).PRESETS.values():
                try:
                    self.circ.addItem(Circuit(v).paper)
                except CircuitError:
                    pass
            self.circ.setCurrentIndex(0)
            self.circ.blockSignals(False)
        s = self.win.current()
        self.spec.setText(s.name if s is not None else "No spectrum selected")
        self.table.blockSignals(True)
        self.table.setRowCount(t.rowCount())
        for i in range(t.rowCount()):
            name = QTableWidgetItem(t.item(i, 0).text())
            name.setFlags(Qt.ItemIsEnabled)
            name.setToolTip(t.item(i, 0).toolTip())
            sel = QTableWidgetItem()
            sel.setFlags(Qt.ItemIsEnabled | Qt.ItemIsUserCheckable)
            sel.setCheckState(Qt.Unchecked if t.item(i, 4).checkState() == Qt.Checked
                              else Qt.Checked)
            val = QTableWidgetItem(t.item(i, 1).text())
            unit = QTableWidgetItem(t.item(i, 6).text() if t.item(i, 6) else "")
            unit.setFlags(Qt.ItemIsEnabled)
            err = QTableWidgetItem(t.item(i, 5).text() if t.item(i, 5) else "")
            err.setFlags(Qt.ItemIsEnabled)
            err.setForeground(t.item(i, 5).foreground() if t.item(i, 5) else err.foreground())
            for c, it in enumerate((name, sel, val, unit, err)):
                self.table.setItem(i, c, it)
        self.table.blockSignals(False)
        r = fp._result(s) if s is not None else None
        from .common import sci
        self.chi.setText(sci(r.chi2, 4) if r is not None else "— (not fitted)")
        self.pts.setText(f"{s.n_active} of {len(s.f)}" if s is not None else "—")

    def _edited(self, it):
        """Edits here go straight into the Circuit fit table."""
        t = self.fitp.table
        i, c = it.row(), it.column()
        if c == 2:
            t.item(i, 1).setText(it.text())
        elif c == 1:
            t.item(i, 4).setCheckState(Qt.Unchecked if it.checkState() == Qt.Checked
                                       else Qt.Checked)

    def _apply_circuit(self):
        txt = self.circ.currentText().strip()
        if txt and txt != self.fitp.circ.text():
            self.fitp.set_circuit_text(txt)
            if self.fitp.circ_err.text():
                self.status.setText(f"<span style='color:#c0392b'>{self.fitp.circ_err.text()}</span>")
            else:
                self.status.setText("")
        self.sync(force=True)

    # ---------------------------------------------------------------- actions
    def calculate(self):
        self.fitp.refresh()
        self.status.setText("Model drawn from the table values (no fitting).")

    def minimize(self):
        self.status.setText("Fitting from these values…")
        self.fitp.run_fit(auto=False)

    def autofit(self):
        self.status.setText("Global search and fit…")
        self.fitp.run_fit(auto=True)

    def copy(self):
        from PySide6.QtWidgets import QApplication
        lines = ["\t".join(["param", "value", "unit", "error %"])]
        for i in range(self.table.rowCount()):
            lines.append("\t".join(self.table.item(i, c).text() for c in (0, 2, 3, 4)))
        lines.append(f"reduced chi2\t{self.chi.text()}")
        lines.append(f"circuit\t{self.fitp.circ.text()}")
        QApplication.clipboard().setText("\n".join(lines))
        self.status.setText("Copied.")
