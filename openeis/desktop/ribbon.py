"""Ribbon toolbar: tabs of grouped, labelled icon buttons."""
from __future__ import annotations

from PySide6.QtCore import QSize, Qt
from PySide6.QtWidgets import (QFrame, QHBoxLayout, QLabel, QSizePolicy, QTabWidget,
                               QToolButton, QVBoxLayout, QWidget)

from .icons import icon


class RibbonGroup(QFrame):
    def __init__(self, title: str):
        super().__init__()
        self.setObjectName("RibbonGroup")
        v = QVBoxLayout(self)
        v.setContentsMargins(4, 2, 4, 0)
        v.setSpacing(0)
        self.row = QHBoxLayout()
        self.row.setSpacing(1)
        v.addLayout(self.row, 1)
        lab = QLabel(title)
        lab.setObjectName("RibbonGroupTitle")
        lab.setAlignment(Qt.AlignHCenter)
        v.addWidget(lab)
        self.buttons = []

    def add(self, text: str, icon_name: str, slot, tip: str = "", checkable=False):
        b = QToolButton()
        b.setObjectName("RibbonButton")
        b.setText(text)
        b.setIcon(icon(icon_name))
        b.setIconSize(QSize(30, 30))
        b.setToolButtonStyle(Qt.ToolButtonTextUnderIcon)
        b.setAutoRaise(True)
        b.setCheckable(checkable)
        b.setMinimumWidth(58)
        b.setMaximumWidth(92)
        b.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Expanding)
        if tip:
            b.setToolTip(f"<b>{text.replace(chr(10), ' ')}</b><br>{tip}")
        if slot is not None:
            (b.toggled if checkable else b.clicked).connect(slot)
        self.row.addWidget(b)
        self.buttons.append(b)
        return b


class Ribbon(QTabWidget):
    """Usage: g = ribbon.group("Fitting", "Fit"); g.add("Auto-fit", "autofit", slot, tip)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("Ribbon")
        self.setDocumentMode(True)
        self.setFixedHeight(118)
        self.pages = {}
        self.buttons = {}

    def page(self, name):
        if name not in self.pages:
            w = QWidget()
            w.setObjectName("RibbonPage")
            h = QHBoxLayout(w)
            h.setContentsMargins(4, 2, 4, 2)
            h.setSpacing(0)
            h.addStretch(1)
            self.pages[name] = h
            self.addTab(w, name)
        return self.pages[name]

    def group(self, page, title) -> RibbonGroup:
        h = self.page(page)
        g = RibbonGroup(title)
        h.insertWidget(h.count() - 1, g)
        return g

    def add(self, group: RibbonGroup, key, text, icon_name, slot, tip="", checkable=False):
        b = group.add(text, icon_name, slot, tip, checkable)
        self.buttons[key] = b
        return b
