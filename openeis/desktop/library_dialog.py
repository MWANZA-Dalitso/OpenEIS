"""Browse the equivalent-circuit model library."""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QComboBox, QDialog, QDialogButtonBox, QHBoxLayout, QHeaderView,
                               QLabel, QLineEdit, QListWidget, QListWidgetItem, QSplitter,
                               QTableWidget, QVBoxLayout, QWidget)

from ..circuits import ELEMENT_HELP, Circuit
from ..library import CATEGORIES, MODELS
from ..schematic import draw_circuit
from .common import PlotCanvas, readonly_item


class LibraryDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Equivalent-circuit library")
        self.resize(1050, 640)
        self.chosen = None

        left = QWidget()
        lv = QVBoxLayout(left)
        self.cat = QComboBox()
        self.cat.addItem("All categories")
        self.cat.addItems(CATEGORIES)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search name, circuit or description…")
        self.list = QListWidget()
        lv.addWidget(self.cat)
        lv.addWidget(self.search)
        lv.addWidget(self.list)

        right = QWidget()
        rv = QVBoxLayout(right)
        self.title = QLabel()
        self.title.setStyleSheet("font-size: 15px; font-weight: 600;")
        self.circ = QLabel()
        self.circ.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.circ.setProperty("role", "code")
        self.schem = PlotCanvas(self, (6, 1.8), toolbar=False)
        self.schem.setMinimumHeight(170)
        self.desc = QLabel()
        self.desc.setWordWrap(True)
        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["Element", "Type", "Physical meaning"])
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        for w in (self.title, self.circ, self.schem, self.desc, self.table):
            rv.addWidget(w)

        sp = QSplitter()
        sp.addWidget(left)
        sp.addWidget(right)
        sp.setStretchFactor(1, 2)
        buttons = QDialogButtonBox()
        self.use = buttons.addButton("Use this model", QDialogButtonBox.AcceptRole)
        buttons.addButton(QDialogButtonBox.Close)
        buttons.accepted.connect(self.accept_model)
        buttons.rejected.connect(self.reject)
        lay = QVBoxLayout(self)
        lay.addWidget(sp)
        hl = QHBoxLayout()
        hl.addWidget(QLabel(f"{len(MODELS)} models. Any other topology can be typed directly "
                            "in the circuit box."))
        hl.addWidget(buttons)
        lay.addLayout(hl)

        self.cat.currentIndexChanged.connect(self.fill)
        self.search.textChanged.connect(self.fill)
        self.list.currentItemChanged.connect(self.show_model)
        self.list.itemDoubleClicked.connect(lambda _: self.accept_model())
        self.fill()

    def fill(self):
        cat = self.cat.currentText()
        q = self.search.text().lower().strip()
        self.list.clear()
        for m in MODELS:
            if cat != "All categories" and m.category != cat:
                continue
            if q and q not in (m.name + m.circuit + m.description + m.category).lower():
                continue
            it = QListWidgetItem(m.name)
            it.setData(Qt.UserRole, m)
            it.setToolTip(m.category)
            self.list.addItem(it)
        if self.list.count():
            self.list.setCurrentRow(0)

    def show_model(self, item):
        if item is None:
            return
        m = item.data(Qt.UserRole)
        self.title.setText(m.name)
        self.circ.setText(f"{m.circuit}      ({m.category})")
        self.desc.setText(m.description)
        c = Circuit(m.circuit)
        self.schem.fig.clear()
        draw_circuit(self.schem.fig.add_subplot(111), c)
        self.schem.draw()
        import numpy as np

        partner = {d["with"]: r for r, d in c.rc_pairs(np.ones(c.n_params)).items()
                   if d["with"] != r}
        self.table.setRowCount(len(c.elements))
        for i, el in enumerate(c.elements):
            text = m.meaning.get(el.label, "")
            if not text and el.label in partner and m.meaning.get(partner[el.label]):
                text = f"capacitance of the {m.meaning[partner[el.label]]} process"
            if not text and el.kind == "L":
                text = "cable / instrument inductance"
            self.table.setItem(i, 0, readonly_item(el.label))
            self.table.setItem(i, 1, readonly_item(ELEMENT_HELP.get(el.kind, el.kind)))
            self.table.setItem(i, 2, readonly_item(text))
        self.table.resizeColumnToContents(0)
        self.table.resizeColumnToContents(1)

    def accept_model(self):
        it = self.list.currentItem()
        if it is not None:
            self.chosen = it.data(Qt.UserRole)
            self.accept()
