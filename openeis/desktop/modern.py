"""'Modern' window style: one light sidebar with grouped sections + content area.

Sidebar (top to bottom): app header, search (Ctrl+K, finds any action or view),
grouped navigation (Dashboard / Validate / Fit / Analyse / Tools), the spectra
list, Help and Settings, project card.
Content: breadcrumb with Import and Export buttons, then the page. The panels
are the same objects as in the classic ribbon layout; only the navigation
around them changes.
"""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (QCompleter, QFrame, QGridLayout, QHBoxLayout, QLabel,
                               QLineEdit, QListWidget, QListWidgetItem, QPushButton,
                               QScrollArea, QToolButton, QVBoxLayout, QWidget)

from .icons import icon
from .common import sci


def _mode_icon(kind, color, px=18):
    """Sun or moon glyph drawn with QPainter so it stays crisp at any scale."""
    import math

    from PySide6.QtCore import QPointF, QRectF
    from PySide6.QtGui import QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap
    dpr = 3
    pm = QPixmap(px * dpr, px * dpr)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    p.scale(dpr, dpr)
    c = QColor(color)
    m = px / 2
    if kind == "sun":
        p.setPen(QPen(c, 1.6, Qt.SolidLine, Qt.RoundCap))
        p.setBrush(Qt.NoBrush)
        p.drawEllipse(QPointF(m, m), px * 0.2, px * 0.2)
        for k in range(8):
            a = k * math.pi / 4
            p.drawLine(QPointF(m + math.cos(a) * px * 0.32, m + math.sin(a) * px * 0.32),
                       QPointF(m + math.cos(a) * px * 0.44, m + math.sin(a) * px * 0.44))
    elif kind == "gear":
        from PySide6.QtGui import QTransform
        body = QPainterPath()
        body.addEllipse(QPointF(m, m), px * 0.30, px * 0.30)
        for k in range(8):                       # eight teeth around the rim
            tooth = QPainterPath()
            tooth.addRoundedRect(QRectF(-px * 0.075, -px * 0.44, px * 0.15, px * 0.16), 1, 1)
            t = QTransform().translate(m, m).rotate(k * 45)
            body = body.united(t.map(tooth))
        hole = QPainterPath()
        hole.addEllipse(QPointF(m, m), px * 0.13, px * 0.13)
        p.setPen(Qt.NoPen)
        p.setBrush(c)
        p.drawPath(body.subtracted(hole))
    else:
        r = px * 0.36
        outer = QPainterPath()
        outer.addEllipse(QRectF(m - r, m - r, 2 * r, 2 * r))
        cut = QPainterPath()
        cut.addEllipse(QRectF(m - r + r * 0.75, m - r - r * 0.45, 2 * r, 2 * r))
        p.setPen(QPen(c, 1.6))
        p.setBrush(Qt.NoBrush)
        p.drawPath(outer.subtracted(cut))
    p.end()
    pm.setDevicePixelRatio(dpr)
    return QIcon(pm)


class ModeSwitch(QToolButton):
    """One button: shows a moon in light mode (click for dark) and a sun in
    dark mode (click for light)."""

    def __init__(self, win):
        super().__init__()
        self.win = win
        self.setObjectName("ModeBtn")
        self.setFixedSize(32, 32)
        self.setIconSize(QSize(18, 18))
        self.setCursor(Qt.PointingHandCursor)
        self.clicked.connect(win.toggle_dark)
        self.update_mode(getattr(win, "scheme", "light"))

    def update_mode(self, scheme):
        dark = scheme == "dark"
        self.setIcon(_mode_icon("sun" if dark else "moon", "#f0efec" if dark else "#141414"))
        gear = getattr(self.win, "_gear_btn", None)
        if gear is not None:
            gear.setIcon(_mode_icon("gear", "#f0efec" if dark else "#141414"))
        self.setToolTip(("Light mode" if dark else "Dark mode") + " (Ctrl+Shift+D)")


def card(title, value="—", sub="", icon_name=None, link=None):
    """Metric card: icon, 'View details ›' link, big value, caption."""
    f = QFrame()
    f.setObjectName("Card")
    v = QVBoxLayout(f)
    v.setContentsMargins(12, 7, 12, 7)
    v.setSpacing(0)
    top = QHBoxLayout()
    if icon_name:
        ic = QLabel()
        ic.setPixmap(icon(icon_name).pixmap(18, 18))
        ic.setObjectName("CardIcon")
        top.addWidget(ic)
    top.addStretch(1)
    if link:
        b = QPushButton("View details ›")
        b.setObjectName("CardLink")
        b.setFlat(True)
        b.clicked.connect(link)
        top.addWidget(b)
    v.addLayout(top)
    val = QLabel(value)
    val.setObjectName("CardValue")
    cap = QLabel(title if not sub else f"{title}")
    cap.setObjectName("CardTitle")
    v.addWidget(val)
    v.addWidget(cap)
    cap.setWordWrap(True)
    cap.setMinimumWidth(60)
    f.value, f.caption = val, cap
    return f


class OverviewPanel(QWidget):
    """Dashboard: metric cards and the spectra sorted into status columns."""

    COLS = (("Not checked", "none"), ("KK pass", "pass"), ("Needs check", "fail"),
            ("Fitted", "fit"))

    def __init__(self, win):
        super().__init__()
        self.win = win
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        self.hello = QLabel("Welcome back")
        self.hello.setObjectName("Hello")
        self.sub = QLabel("Import spectra, check them with Lin-KK, fit and report.")
        self.sub.setObjectName("Muted")
        outer.addWidget(self.hello)
        outer.addWidget(self.sub)
        outer.addSpacing(10)
        grid = QHBoxLayout()
        grid.setSpacing(12)
        self.c_spec = card("Spectra in the project", "0", icon_name="nyquist",
                           link=lambda: win.go(win.explorer))
        self.c_kk = card("Lin-KK pass", "0 / 0", icon_name="kk", link=lambda: win.go(win.valid))
        self.c_fit = card("Fitted", "0", icon_name="autofit", link=lambda: win.go(win.fitp))
        self.c_rep = card("Results folder", "—", icon_name="results_folder",
                          link=lambda: win.fitp.open_dir())
        for c in (self.c_spec, self.c_kk, self.c_fit, self.c_rep):
            grid.addWidget(c, 1)
        outer.addLayout(grid)
        outer.addSpacing(12)
        row = QHBoxLayout()
        lab = QLabel("Spectra by status")
        lab.setObjectName("Section")
        row.addWidget(lab)
        row.addStretch(1)
        b = QPushButton("Check all with Lin-KK")
        b.setObjectName("Dark")
        b.clicked.connect(self.check_all)
        row.addWidget(b)
        outer.addLayout(row)
        cols = QHBoxLayout()
        cols.setSpacing(12)
        self.lists = {}
        for title, kind in self.COLS:
            box = QFrame()
            box.setObjectName("Column")
            v = QVBoxLayout(box)
            v.setContentsMargins(10, 10, 10, 10)
            head = QHBoxLayout()
            pill = QLabel(title)
            pill.setObjectName("Pill")
            pill.setProperty("kind", kind)
            cnt = QLabel("0")
            cnt.setObjectName("Badge")
            head.addWidget(pill)
            head.addWidget(cnt)
            head.addStretch(1)
            v.addLayout(head)
            lst = QListWidget()
            lst.setObjectName("ColumnList")
            lst.setFrameShape(QFrame.NoFrame)
            lst.itemDoubleClicked.connect(self.open_item)
            v.addWidget(lst, 1)
            cols.addWidget(box, 1)
            self.lists[kind] = (lst, cnt)
        outer.addLayout(cols, 1)

    def status(self, s):
        from ..validity import spectrum_key

        v = self.win.valid
        r = v.results.get((spectrum_key(s), v.settings()))
        if r is None:
            return "none"
        return "pass" if r.kk.mean_residual_pct < 1 else "fail"

    def refresh(self):
        pr = self.win.project
        for lst, cnt in self.lists.values():
            lst.clear()
        n_pass = n_checked = 0
        for i, s in enumerate(pr.spectra):
            st = self.status(s)
            n_checked += st != "none"
            n_pass += st == "pass"
            T = "" if s.T_C is None else f"  ·  {s.T_C:g} °C"
            it = QListWidgetItem(f"{s.name}\n{s.n_active}/{s.f.size} points{T}")
            it.setData(Qt.UserRole, i)
            it.setToolTip("Double-click to open")
            self.lists[st][0].addItem(it)
            if s.name in pr.fits:
                r = pr.fits[s.name]
                it2 = QListWidgetItem(f"{s.name}\n{r.circuit.string}\nχ² {sci(r.chi2, 3)}")
                it2.setData(Qt.UserRole, i)
                self.lists["fit"][0].addItem(it2)
        for kind, (lst, cnt) in self.lists.items():
            cnt.setText(str(lst.count()))
        self.c_spec.value.setText(str(len(pr.spectra)))
        self.c_kk.value.setText(f"{n_pass} / {n_checked}" if n_checked else "0")
        self.c_kk.caption.setText("Lin-KK pass / checked")
        self.c_fit.value.setText(str(len(pr.fits)))
        s = self.win.current()
        folder = self.win.output_dir([s] if s else [], quiet=True) if s else None
        self.c_rep.value.setText(folder.parent.name if folder else "—")
        self.c_rep.caption.setText("OpenEIS_results in this folder")

    def open_item(self, it):
        self.win.list.selectRow(it.data(Qt.UserRole))
        self.win.go(self.win.valid)

    def check_all(self):
        """Lin-KK for every spectrum (in the background, one worker each)."""
        from ..validity import spectrum_key

        v = self.win.valid
        n = 0
        for s in self.win.project.spectra:
            if s.n_active < 8:
                continue
            ck = (spectrum_key(s), v.settings())
            if ck not in v.results:
                v.start(s, ck)
                n += 1
        self.win.statusBar().showMessage(f"Lin-KK started for {n} spectra", 4000)


class ModernShell(QWidget):
    GROUPS = None

    def __init__(self, win):
        super().__init__()
        self.win = win
        self.setObjectName("ModernShell")
        W = win
        self.overview = OverviewPanel(win)
        W.tabs.insertTab(0, self.overview, "Overview")
        W.panels.insert(0, self.overview)
        from .circuit_tools import CircuitsPage
        self.circuits = CircuitsPage(win)
        W.tabs.addTab(self.circuits, "My circuits")
        W.panels.append(self.circuits)
        # group -> [(label, icon, panel)]
        self.groups = [
            ("Dashboard", [("Overview", "preview", self.overview),
                           ("Data Explorer", "nyquist", W.explorer),
                           ("Masking", "mask", W.data)]),
            ("Validate", [("Lin-KK & Z-HIT", "kk", W.valid), ("DRT", "drt", W.drt)]),
            ("Fit", [("Circuit fit", "autofit", W.fitp),
                     ("My circuits", "circuit", self.circuits),
                     ("Series & Arrhenius", "arrhenius", W.series)]),
            ("Analyse", [("Results vs metadata", "preview", W.preview),
                         ("Interface ASR", "asr", W.iface),
                         ("DC polarization", "dc", W.dc), ("Mott–Schottky", "ms", W.ms)]),
            ("Tools", [("Simulator", "simulator", W.sim)]),
        ]
        self.where = {p: (g, lab) for g, items in self.groups for lab, _, p in items}

        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)

        # ---------------------------------------------------------- sidebar
        side = QFrame()
        side.setObjectName("Sidebar")
        side.setFixedWidth(232)
        sl = QVBoxLayout(side)
        sl.setContentsMargins(14, 14, 14, 12)
        sl.setSpacing(4)
        head = QHBoxLayout()
        logo = QLabel()
        logo.setPixmap(icon("nyquist").pixmap(34, 34))
        logo.setObjectName("Logo")
        head.addWidget(logo)
        hv = QVBoxLayout()
        hv.setSpacing(0)
        self.app_title = QLabel("OpenEIS")
        self.app_title.setObjectName("AppTitle")
        self.app_sub = QLabel("Unsaved project")
        self.app_sub.setObjectName("Muted")
        hv.addWidget(self.app_title)
        hv.addWidget(self.app_sub)
        head.addLayout(hv, 1)
        sl.addLayout(head)
        sl.addSpacing(6)
        self.search = QLineEdit()
        self.search.setObjectName("Search")
        self.search.setPlaceholderText("Search        Ctrl+K")
        self.search.setClearButtonEnabled(True)
        sl.addWidget(self.search)
        self._actions = {}
        self._build_search()
        sl.addSpacing(6)

        self.nav = QListWidget()
        self.nav.setObjectName("Nav")
        self.nav.setFrameShape(QFrame.NoFrame)
        self.nav.setIconSize(QSize(18, 18))
        for g, items in self.groups:
            h = QListWidgetItem(g)
            h.setFlags(Qt.NoItemFlags)
            h.setData(Qt.UserRole + 1, "header")
            f = h.font()
            f.setPointSizeF(f.pointSizeF() * 0.9)
            h.setFont(f)
            h.setSizeHint(QSize(10, 24))
            self.nav.addItem(h)
            for lab, ic, p in items:
                it = QListWidgetItem(icon(ic), lab)
                it.setData(Qt.UserRole, p)
                it.setSizeHint(QSize(10, 29))
                self.nav.addItem(it)
        self.nav.itemClicked.connect(lambda it: it.data(Qt.UserRole) and win.go(it.data(Qt.UserRole)))
        sl.addWidget(self.nav, 1)

        # The spectra list with sample geometry is too tall for the nav
        # column, so it sits as a docked panel on the right of the page.
        dock = win.spectra_dock
        dock.setWindowTitle("Spectra")
        win.removeDockWidget(dock)
        win.addDockWidget(Qt.RightDockWidgetArea, dock)
        dock.show()
        dock.setMinimumWidth(230)
        dock.widget().setMinimumWidth(0)
        from PySide6.QtCore import QTimer
        QTimer.singleShot(0, lambda: win.resizeDocks([dock], [250], Qt.Horizontal))

        bottom = QHBoxLayout()
        for text, ic, slot in (("Help", "help", win.about), ("Settings", "style", self.settings_menu)):
            b = QToolButton()
            b.setObjectName("ModeBtn")
            b.setIcon(_mode_icon("gear", "#141414") if ic == "style" else icon(ic))
            b.setIconSize(QSize(18, 18))
            b.setFixedSize(34, 34)
            b.setToolTip(text)
            b.setCursor(Qt.PointingHandCursor)
            b.clicked.connect(slot)
            bottom.addWidget(b)
            if ic == "style":
                win._gear_btn = b
        self.mode = ModeSwitch(win)
        self.mode.setFixedSize(34, 34)
        bottom.addWidget(self.mode)
        bottom.addStretch(1)
        bottom.setSpacing(10)
        sl.addLayout(bottom)
        lay.addWidget(side)

        # ---------------------------------------------------------- content
        right = QFrame()
        right.setObjectName("Right")
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.setSpacing(0)
        top = QFrame()
        top.setObjectName("TopBar")
        tl = QHBoxLayout(top)
        tl.setContentsMargins(20, 10, 16, 10)
        self.crumb = QLabel("")
        self.crumb.setObjectName("Crumb")
        tl.addWidget(self.crumb, 1)
        self.b_spec = QPushButton(icon("overlay"), "  Spectra")
        self.b_spec.setObjectName("Light")
        self.b_spec.setCheckable(True)
        self.b_spec.setChecked(True)
        self.b_spec.setToolTip("Show or hide the spectra list")
        self.b_spec.toggled.connect(win.spectra_dock.setVisible)
        win.spectra_dock.visibilityChanged.connect(
            lambda v: (self.b_spec.blockSignals(True), self.b_spec.setChecked(v),
                       self.b_spec.blockSignals(False)))
        tl.addWidget(self.b_spec)
        for text, ic, slot, name in (("Export", "pdf", self.export_current, "Light"),
                                     ("Import", "add", win.import_files, "Light")):
            b = QPushButton(icon(ic), "  " + text)
            b.setObjectName(name)
            b.clicked.connect(slot)
            tl.addWidget(b)
        rl.addWidget(top)
        page = QFrame()
        page.setObjectName("Page")
        pl = QVBoxLayout(page)
        pl.setContentsMargins(22, 16, 22, 16)
        pl.setSpacing(2)
        self.title = QLabel("")
        self.title.setObjectName("Hello")
        self.subtitle = QLabel("")
        self.subtitle.setObjectName("Muted")
        pl.addWidget(self.title)
        pl.addWidget(self.subtitle)
        pl.addSpacing(8)
        win.tabs.tabBar().hide()
        win.tabs.setDocumentMode(True)
        pl.addWidget(win.tabs, 1)
        wrap = QHBoxLayout()
        wrap.setContentsMargins(12, 0, 12, 12)
        wrap.addWidget(page)
        rl.addLayout(wrap, 1)
        lay.addWidget(right, 1)

        win.valid.enable_cards()
        win.fitp.enable_cards()
        win.drt.enable_cards()
        win.series.sview.setCurrentText("Arrhenius")
        win.explorer.sidechk.setChecked(False)   # one large plot; side plots via Options
        win.tabs.currentChanged.connect(lambda _: self.sync())
        QShortcut(QKeySequence("Ctrl+K"), win, activated=self.focus_search)
        win.tabs.setCurrentWidget(self.overview)

    # -------------------------------------------------------------- search
    def _build_search(self):
        names = []
        for b in getattr(self.win.ribbon, "buttons", {}).values():
            if b.isCheckable():
                continue
            label = b.text().replace("\n", " ").replace("- ", "")
            self._actions[label] = b.click
            names.append(label)
        for g, items in (self.groups if hasattr(self, "groups") else []):
            for lab, _, p in items:
                self._actions[f"Go to {lab}"] = lambda p=p: self.win.go(p)
                names.append(f"Go to {lab}")
        self.completer = QCompleter(sorted(set(names)), self)
        self.completer.setCaseSensitivity(Qt.CaseInsensitive)
        self.completer.setFilterMode(Qt.MatchContains)
        self.completer.activated.connect(self.run_action)
        self.search.setCompleter(self.completer)
        self.search.returnPressed.connect(lambda: self.run_action(self.search.text()))

    def run_action(self, text):
        fn = self._actions.get(text)
        if fn is None:
            hits = [k for k in self._actions if text.lower() in k.lower()]
            fn = self._actions[hits[0]] if len(hits) == 1 else None
        if fn is not None:
            self.search.clear()
            fn()

    def focus_search(self):
        if not any(k.startswith("Go to") for k in self._actions):
            self._build_search()
        self.search.setFocus()
        self.search.selectAll()

    def settings_menu(self):
        from PySide6.QtGui import QCursor
        from PySide6.QtWidgets import QMenu

        m = QMenu(self)
        m.addAction("Graph style…", self.win.graph_style)
        m.addAction("Dark / light mode", self.win.toggle_dark)
        m.addSeparator()
        m.addAction("Classic ribbon layout (after restart)",
                    lambda: self.win.set_ui_style("classic"))
        m.exec(QCursor.pos())

    def export_current(self):
        """Export of the page shown: Lin-KK result, fit report, or the graph."""
        p = self.win.tabs.currentWidget()
        W = self.win
        if p is W.valid:
            W.valid.export()
        elif p is W.fitp:
            W.fitp.report_now()
        elif p is W.series:
            W.series.series_pdf()
        else:
            W.export_graph()

    # -------------------------------------------------------------- state
    def sync(self):
        p = self.win.tabs.currentWidget()
        g, lab = self.where.get(p, ("Dashboard", "Overview"))
        self.nav.blockSignals(True)
        for i in range(self.nav.count()):
            it = self.nav.item(i)
            if it.data(Qt.UserRole) is p:
                self.nav.setCurrentItem(it)
        self.nav.blockSignals(False)
        proj = self.win.path.stem if self.win.path else "Unsaved project"
        self.app_sub.setText(proj)
        s = self.win.current()
        folder = Path(s.meta.get("source_dir", "")).name if s is not None else ""
        self.crumb.setText(f"{proj}   /   {g}   /   <b>{lab}</b>")
        if p is self.overview:
            n = len(self.win.project.spectra)
            self.title.setText("Overview")
            self.subtitle.setText(f"{n} spectra" + (f"  ·  {folder}" if folder else "")
                                  if n else "Import spectra to start: Import (top right) "
                                  "or drop files on the window.")
            self.overview.refresh()
        else:
            self.title.setText(lab)
            self.subtitle.setText(
                f"{s.name}  ·  {s.n_active} of {s.f.size} points  ·  "
                f"{s.f.min():.3g} Hz – {s.f.max():.3g} Hz" if s is not None
                else "No spectrum selected")
